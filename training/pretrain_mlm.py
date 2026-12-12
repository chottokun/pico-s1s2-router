#!/usr/bin/env python3
"""Stage 2: Masked Language Modeling (MLM) pretraining for PicoIntent-JA-90.

Uses the self-contained `PicoIntentConfig` and `PicoIntentForMaskedLM` from
`pico_s1s2_router` (zero external remote-code downloads).

Default hyperparameters reproduce the original Colab T4 run (~50 seconds):
  - Architecture: vocab=3072, projections=10, hidden=32, intermediate=64,
    heads=1, layers=2, embedding=1024 (90,912 base params / 127,146 MLM params)
  - Corpus: Japanese Wikipedia 20231101.ja shard 0 (60,000 sentences packed
    with EOS into 256-token blocks)
  - Masking: BERT-style 15% masking on regular subwords only (token_id > 260,
    excluding special tokens 0..4 and UTF-8 byte-fallback pieces 5..260)
  - Optimizer: AdamW(lr=2e-3, wd=0.01) + OneCycleLR(max_lr=2e-3), batch=64,
    2,000 steps (observed loss: 8.030 -> 4.95)

Example (full Wikipedia reproduction on GPU):
    python3 training/pretrain_mlm.py \
      --tokenizer ./pretrain_out/pico_intent_ja_sp.model \
      --output-dir ./pretrain_out/mlm_base

Example (offline CPU smoke test):
    python3 training/pretrain_mlm.py \
      --tokenizer ./models/pico_intent_ja_sp.model \
      --input-text ./corpus.txt --steps 10 --batch-size 4 --max-len 64 \
      --output-dir ./tmp_mlm
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
import time
from download_utils import download_with_retry
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from safetensors.torch import save_file

from pico_s1s2_router.configuration_pico_intent import PicoIntentConfig
from pico_s1s2_router.modeling_pico_intent import PicoIntentForMaskedLM

WIKI_JA_SHARD0_URL = (
    "https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/20231101.ja/train/0.parquet"
)


def load_wikipedia_sentences(
    parquet_path: Path,
    pool_size: int = 120_000,
    num_sentences: int = 60_000,
    seed: int = 42,
) -> list[str]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    sentences: list[str] = []
    for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
        for text in batch.column("text").to_pylist():
            for line in text.split("\n"):
                for s in re.split(r"(?<=。)", line):
                    s = s.strip()
                    if 10 <= len(s) <= 200 and not s.startswith(("=", "|", "*", "#")):
                        sentences.append(s)
        if len(sentences) >= pool_size:
            break
    rng = random.Random(seed)
    rng.shuffle(sentences)
    return sentences[:num_sentences]


def pack_token_blocks(
    sp: spm.SentencePieceProcessor,
    sentences: list[str],
    max_len: int = 256,
) -> np.ndarray:
    stream: list[int] = []
    eos_id = sp.eos_id()
    for s in sentences:
        stream.extend(sp.encode(s))
        stream.append(eos_id)
    n_blocks = len(stream) // max_len
    if n_blocks == 0:
        raise ValueError(
            f"Corpus too small to form a single {max_len}-token block (got {len(stream)} tokens)."
        )
    return np.array(stream[: n_blocks * max_len], dtype=np.int64).reshape(n_blocks, max_len)


def make_mlm_batch(
    block_ids: np.ndarray,
    mask_id: int,
    vocab_size: int,
    device: str,
    min_maskable_id: int = 261,
    mask_prob: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a BERT-style MLM batch masking regular subwords only (id >= min_maskable_id)."""
    x = torch.tensor(block_ids, dtype=torch.long)
    labels = torch.full_like(x, -100)
    cand = (x >= min_maskable_id).float()
    sel = (torch.rand_like(cand) < mask_prob) & (cand > 0)
    # Fallback if a tiny smoke-test batch has no selected tokens
    if not sel.any() and (cand > 0).any():
        first_idx = torch.nonzero(cand > 0, as_tuple=False)[0]
        sel[first_idx[0], first_idx[1]] = True
    labels[sel] = x[sel]
    r = torch.rand_like(x, dtype=torch.float)
    x[sel & (r < 0.8)] = mask_id
    rand_mask = sel & (r >= 0.8) & (r < 0.9)
    if rand_mask.any():
        low = min(min_maskable_id, vocab_size - 1)
        x[rand_mask] = torch.randint(low, vocab_size, size=(int(rand_mask.sum()),))
    return x.to(device), labels.to(device)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 2: MLM pretraining for PicoIntent-JA-90 (standalone, no remote code)."
    )
    parser.add_argument("--tokenizer", type=Path, required=True, help="Path to SentencePiece .model file.")
    parser.add_argument("--output-dir", type=Path, default=Path("./pretrain_out/mlm_base"))
    parser.add_argument(
        "--input-text",
        type=Path,
        default=None,
        help="Optional local UTF-8 text file (one sentence per line). If omitted, downloads Wikipedia ja shard 0.",
    )
    parser.add_argument("--wiki-url", type=str, default=WIKI_JA_SHARD0_URL)
    parser.add_argument("--cache-dir", type=Path, default=Path("./.cache_pretrain"))
    parser.add_argument("--num-sentences", type=int, default=60_000)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--save-mlm-head", action="store_true", help="Also save full MLM state_dict (.pt).")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"[mlm] device={device}")

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    vocab_size = sp.get_piece_size()
    mask_id = sp.piece_to_id("[MASK]")
    if mask_id < 0:
        raise ValueError("Tokenizer does not contain '[MASK]' token.")
    print(f"[mlm] tokenizer={args.tokenizer} | vocab={vocab_size} | mask_id={mask_id}")

    if args.input_text is not None:
        sentences = [
            ln.strip()
            for ln in args.input_text.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        random.shuffle(sentences)
        sentences = sentences[: args.num_sentences]
    else:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        pq_path = args.cache_dir / "wiki_ja_0.parquet"
        if not pq_path.exists():
            print(f"[mlm] Downloading {args.wiki_url} -> {pq_path}")
            download_with_retry(args.wiki_url, pq_path)
        sentences = load_wikipedia_sentences(
            pq_path, num_sentences=args.num_sentences, seed=args.seed
        )
    print(f"[mlm] sentences={len(sentences)}")

    blocks = pack_token_blocks(sp, sentences, max_len=args.max_len)
    print(f"[mlm] packed blocks={blocks.shape}")

    cfg = PicoIntentConfig(
        vocab_size=vocab_size,
        projections=10,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=1,
        num_hidden_layers=2,
        embedding_size=1024,
    )
    model = PicoIntentForMaskedLM(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    base_params = sum(p.numel() for p in model.atto.parameters())
    print(f"[mlm] total_params={total_params:,} | base_encoder_params={base_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps)

    # Special tokens (0..4) + UTF-8 byte-fallback pieces (5..260) are excluded from masking.
    min_maskable_id = 261 if vocab_size > 261 else 5

    model.train()
    t0 = time.time()
    last_loss = float("nan")
    for step in range(1, args.steps + 1):
        idx = np.random.randint(0, len(blocks), size=args.batch_size)
        x, labels = make_mlm_batch(
            blocks[idx],
            mask_id=mask_id,
            vocab_size=vocab_size,
            device=device,
            min_maskable_id=min_maskable_id,
        )
        out = model(input_ids=x, labels=labels)
        opt.zero_grad()
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(out.loss.item())
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(f"[mlm] step {step}/{args.steps}: loss={last_loss:.4f} ({time.time() - t0:.1f}s)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.atto.save_pretrained(args.output_dir)
    flat_weights = args.output_dir / "pico_intent_ja_90_mlm_base.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in model.atto.state_dict().items()}, str(flat_weights))
    if args.save_mlm_head:
        torch.save(model.state_dict(), args.output_dir / "pico_intent_ja_mlm.pt")
    print(
        f"[mlm] Saved base encoder -> {args.output_dir} "
        f"(flat safetensors sha256={sha256_file(flat_weights)})"
    )

    # Sanity probe
    model.eval()
    probe = "日本は島国であり、富士山はその象徴である。"
    pieces = sp.encode(probe, out_type=str)
    ids = sp.encode(probe)
    target_pos = next((i for i, p in enumerate(pieces) if "富士" in p), None)
    if target_pos is not None:
        x_probe = torch.tensor([ids], dtype=torch.long, device=device)
        orig = x_probe[0, target_pos].item()
        x_probe[0, target_pos] = mask_id
        with torch.no_grad():
            logits = model(input_ids=x_probe).logits[0, target_pos]
            top = torch.topk(logits, 5).indices.tolist()
        print(
            f"[mlm] Sanity probe: masked '{sp.id_to_piece(orig)}' -> "
            f"top5={[sp.id_to_piece(t) for t in top]}"
        )


if __name__ == "__main__":
    main()

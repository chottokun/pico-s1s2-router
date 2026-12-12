#!/usr/bin/env python3
"""Stage 3: General Japanese embedding distillation (JSNLI + ruri-v3-310m).

Initializes `PicoIntentModel` (90,912 params) from Stage 2 MLM base weights and
distills general Japanese sentence semantics using:
  - Triplets: `shunk031/jsnli` (with-filtering; 20,000 train / 500 eval triplets)
  - Teacher: `cl-nagoya/ruri-v3-310m` (cosine similarity matrix MSE)
  - Objective: MNRL (scale=20.0, in-batch + hard negatives) + 1.0 * similarity MSE
  - Pooling: masked max-pooling + L2 normalization (matching `PicoIntentEmbedder`)

Default hyperparameters reproduce the original Colab L4 run (~2.5 min;
eval triplet accuracy 0.516 -> 0.860 vs teacher 0.942).

Example (full JSNLI + ruri-v3-310m reproduction on GPU):
    python3 training/distill_general.py \
      --tokenizer ./pretrain_out/pico_intent_ja_sp.model \
      --base-weights ./pretrain_out/mlm_base/model.safetensors \
      --output-dir ./pretrain_out/embed

Example (offline CPU smoke test with local JSONL triplets):
    python3 training/distill_general.py \
      --tokenizer ./models/pico_intent_ja_sp.model \
      --base-weights ./tmp_mlm/model.safetensors \
      --triplets-jsonl ./tmp_triplets.jsonl --teacher none --batch-size 4 \
      --output-dir ./tmp_embed
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from download_utils import download_with_retry
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from pico_s1s2_router.configuration_pico_intent import PicoIntentConfig
from pico_s1s2_router.modeling_pico_intent import PicoIntentModel

JSNLI_PARQUET_API = "https://huggingface.co/api/datasets/shunk031/jsnli/parquet/with-filtering"


def load_jsnli_triplets(
    cache_dir: Path,
    n_train: int = 20_000,
    n_eval: int = 500,
    seed: int = 42,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    import pandas as pd

    cache_dir.mkdir(parents=True, exist_ok=True)

    def _load_split(split: str) -> pd.DataFrame:
        path = cache_dir / f"jsnli_{split}.parquet"
        if not path.exists():
            url = f"{JSNLI_PARQUET_API}/{split}/0.parquet"
            print(f"[distill] Downloading {url} -> {path}")
            download_with_retry(url, path)
        return pd.read_parquet(path)

    def _build_triplets(df: pd.DataFrame, limit: int) -> list[tuple[str, str, str]]:
        groups: dict[str, dict[str, list[str]]] = {}
        for _, row in df.iterrows():
            g = groups.setdefault(row["premise"], {"entailment": [], "contradiction": []})
            # JSNLI parquet integer labels: 0=entailment, 1=neutral, 2=contradiction
            if row["label"] == 0:
                g["entailment"].append(row["hypothesis"])
            elif row["label"] == 2:
                g["contradiction"].append(row["hypothesis"])
        triplets = [
            (premise, pos, neg)
            for premise, g in groups.items()
            for pos in g["entailment"]
            for neg in g["contradiction"]
        ]
        rng = random.Random(seed)
        rng.shuffle(triplets)
        return triplets[:limit]

    train_triplets = _build_triplets(_load_split("train"), n_train)
    eval_triplets = _build_triplets(_load_split("validation"), n_eval)
    return train_triplets, eval_triplets


def load_jsonl_triplets(path: Path) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    rows: list[tuple[str, str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rows.append((obj["premise"], obj["positive"], obj["negative"]))
    split = max(1, int(len(rows) * 0.8))
    return rows[:split], rows[split:] or rows[:1]


def student_encode(
    student: PicoIntentModel,
    sp: spm.SentencePieceProcessor,
    texts: list[str],
    device: str,
    max_len: int = 128,
) -> torch.Tensor:
    enc = [sp.encode(t)[:max_len] or [sp.unk_id()] for t in texts]
    maxlen = max(len(e) for e in enc)
    ids = torch.zeros(len(enc), maxlen, dtype=torch.long)
    mask = torch.zeros(len(enc), maxlen, dtype=torch.long)
    for i, e in enumerate(enc):
        ids[i, : len(e)] = torch.tensor(e, dtype=torch.long)
        mask[i, : len(e)] = 1
    out = student(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state
    m = mask.unsqueeze(-1).to(out.dtype).to(device)
    pooled = (out * m).masked_fill(m == 0, -1e9).max(dim=1).values
    return F.normalize(pooled, dim=-1)


def triplet_accuracy(encode_fn, triplets: list[tuple[str, str, str]], batch_size: int = 256) -> float:
    ok = 0
    for i in range(0, len(triplets), batch_size):
        chunk = triplets[i : i + batch_size]
        a = encode_fn([c[0] for c in chunk])
        p = encode_fn([c[1] for c in chunk])
        n = encode_fn([c[2] for c in chunk])
        if isinstance(a, np.ndarray):
            a, p, n = map(torch.from_numpy, (a, p, n))
        ok += int(((a * p).sum(-1) > (a * n).sum(-1)).sum())
    return ok / max(1, len(triplets))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3: General Japanese embedding distillation for PicoIntent-JA-90."
    )
    parser.add_argument("--tokenizer", type=Path, required=True, help="Path to SentencePiece .model file.")
    parser.add_argument(
        "--base-weights",
        type=Path,
        required=True,
        help="Path to Stage 2 MLM base weights (.safetensors).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("./pretrain_out/embed"))
    parser.add_argument(
        "--triplets-jsonl",
        type=Path,
        default=None,
        help="Optional local JSONL with keys {premise, positive, negative} for offline smoke testing.",
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("./.cache_pretrain"))
    parser.add_argument("--n-train", type=int, default=20_000)
    parser.add_argument("--n-eval", type=int, default=500)
    parser.add_argument(
        "--teacher",
        type=str,
        default="cl-nagoya/ruri-v3-310m",
        help="SentenceTransformer teacher model ID, or 'none' for MNRL-only offline smoke test.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--distill-weight", type=float, default=1.0)
    parser.add_argument("--mnrl-scale", type=float, default=20.0)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"[distill] device={device}")

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    vocab_size = sp.get_piece_size()

    if args.triplets_jsonl is not None:
        train_triplets, eval_triplets = load_jsonl_triplets(args.triplets_jsonl)
    else:
        train_triplets, eval_triplets = load_jsnli_triplets(
            args.cache_dir, n_train=args.n_train, n_eval=args.n_eval, seed=args.seed
        )
    print(f"[distill] train_triplets={len(train_triplets)} | eval_triplets={len(eval_triplets)}")

    cfg = PicoIntentConfig(
        vocab_size=vocab_size,
        projections=10,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=1,
        num_hidden_layers=2,
        embedding_size=1024,
    )
    student = PicoIntentModel(cfg).to(device)
    student.load_state_dict(load_file(str(args.base_weights)))
    print(f"[distill] student_params={sum(p.numel() for p in student.parameters()):,}")

    teacher_map: dict[str, np.ndarray] | None = None
    if args.teacher.lower() != "none":
        from sentence_transformers import SentenceTransformer

        teacher = SentenceTransformer(args.teacher, device=device)
        uniq = sorted({t for trip in train_triplets + eval_triplets for t in trip})
        print(f"[distill] Encoding {len(uniq)} unique sentences with teacher {args.teacher}...")
        t0 = time.time()
        teacher_vecs = teacher.encode(
            uniq,
            batch_size=256,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        teacher_map = {t: teacher_vecs[i] for i, t in enumerate(uniq)}
        print(f"[distill] Teacher encoded in {time.time() - t0:.1f}s")

        def _teacher_encode(texts: list[str]) -> np.ndarray:
            assert teacher_map is not None
            return np.stack([teacher_map[t] for t in texts])

        print(f"[distill] teacher eval triplet acc: {triplet_accuracy(_teacher_encode, eval_triplets):.4f}")

    student.eval()
    with torch.no_grad():
        acc_before = triplet_accuracy(
            lambda ts: student_encode(student, sp, ts, device, max_len=args.max_len), eval_triplets
        )
    print(f"[distill] student BEFORE eval triplet acc: {acc_before:.4f}")

    student.train()
    steps = max(1, len(train_triplets) // args.batch_size)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    t0 = time.time()
    for step in range(1, steps + 1):
        start = (step - 1) * args.batch_size
        chunk = train_triplets[start : start + args.batch_size]
        if not chunk:
            chunk = train_triplets[: args.batch_size]
        a = student_encode(student, sp, [c[0] for c in chunk], device, max_len=args.max_len)
        p = student_encode(student, sp, [c[1] for c in chunk], device, max_len=args.max_len)
        n = student_encode(student, sp, [c[2] for c in chunk], device, max_len=args.max_len)
        cand = torch.cat([p, n], dim=0)
        scores = a @ cand.T
        targets = torch.arange(len(chunk), device=device)
        loss_mnrl = F.cross_entropy(scores * args.mnrl_scale, targets)

        if teacher_map is not None:
            with torch.no_grad():
                ta = torch.from_numpy(np.stack([teacher_map[c[0]] for c in chunk])).to(device)
                tcand = torch.from_numpy(
                    np.concatenate(
                        [
                            np.stack([teacher_map[c[1]] for c in chunk]),
                            np.stack([teacher_map[c[2]] for c in chunk]),
                        ]
                    )
                ).to(device)
                t_scores = ta @ tcand.T
            loss_distill = F.mse_loss(scores, t_scores)
            loss = loss_mnrl + args.distill_weight * loss_distill
        else:
            loss_distill = torch.tensor(0.0, device=device)
            loss = loss_mnrl

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % args.log_every == 0 or step == steps:
            print(
                f"[distill] step {step}/{steps}: mnrl={loss_mnrl.item():.3f} "
                f"distill={loss_distill.item():.4f} ({time.time() - t0:.1f}s)"
            )

    student.eval()
    with torch.no_grad():
        acc_after = triplet_accuracy(
            lambda ts: student_encode(student, sp, ts, device, max_len=args.max_len), eval_triplets
        )
    print(f"[distill] student AFTER eval triplet acc: {acc_after:.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(args.output_dir)
    flat_weights = args.output_dir / "pico_intent_ja_90.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in student.state_dict().items()}, str(flat_weights))
    print(
        f"[distill] Saved distilled encoder -> {flat_weights} "
        f"(sha256={sha256_file(flat_weights)})"
    )


if __name__ == "__main__":
    main()

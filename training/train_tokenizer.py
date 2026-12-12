#!/usr/bin/env python3
"""Stage 1: Train the 3,072-vocab Japanese SentencePiece tokenizer from scratch.

Reproduces `models/pico_intent_ja_sp.model` (originally trained on Colab CPU
from `wikimedia/wikipedia` 20231101.ja shard 0: 40,000 articles -> 400,000
sentences -> SentencePiece Unigram vocab=3,072 with byte_fallback=True and
character_coverage=0.98).

Example (full Wikipedia reproduction):
    python3 training/train_tokenizer.py --output-dir ./pretrain_out

Example (offline smoke test with local text file):
    python3 training/train_tokenizer.py --input-text ./corpus.txt --vocab-size 512 --output-dir ./tmp_tok
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
from download_utils import download_with_retry
from pathlib import Path

import sentencepiece as spm

WIKI_JA_SHARD0_URL = (
    "https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/20231101.ja/train/0.parquet"
)


def extract_sentences_from_wikipedia(
    parquet_path: Path,
    max_articles: int = 40_000,
    min_chars: int = 10,
    max_chars: int = 200,
) -> list[str]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    texts: list[str] = []
    for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
        texts.extend(batch.column("text").to_pylist())
        if len(texts) >= max_articles:
            break
    print(f"[tokenizer] Wikipedia articles loaded: {len(texts)}")

    sentences: list[str] = []
    for text in texts:
        for line in text.split("\n"):
            for s in re.split(r"(?<=。)", line):
                s = s.strip()
                if min_chars <= len(s) <= max_chars and not s.startswith(("=", "|", "*", "#")):
                    sentences.append(s)
    return sentences


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 1: Train Japanese SentencePiece Unigram tokenizer for PicoIntent-JA-90."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("./pretrain_out"))
    parser.add_argument("--model-prefix", type=str, default="pico_intent_ja_sp")
    parser.add_argument(
        "--input-text",
        type=Path,
        default=None,
        help="Optional local UTF-8 text file (one sentence per line). If omitted, downloads Wikipedia ja shard 0.",
    )
    parser.add_argument("--wiki-url", type=str, default=WIKI_JA_SHARD0_URL)
    parser.add_argument("--cache-dir", type=Path, default=Path("./.cache_pretrain"))
    parser.add_argument("--max-articles", type=int, default=40_000)
    parser.add_argument("--num-train-lines", type=int, default=400_000)
    parser.add_argument("--num-heldout-lines", type=int, default=1_000)
    parser.add_argument("--vocab-size", type=int, default=3072)
    parser.add_argument("--character-coverage", type=float, default=0.98)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--compare-tokenizer",
        type=str,
        default=None,
        help="Optional HF tokenizer ID (e.g. cl-nagoya/ruri-v3-30m) to compare fragmentation ratio.",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    if args.input_text is not None:
        raw_lines = [
            ln.strip()
            for ln in args.input_text.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        sentences = raw_lines
        print(f"[tokenizer] Loaded {len(sentences)} sentences from {args.input_text}")
    else:
        pq_path = args.cache_dir / "wiki_ja_0.parquet"
        if not pq_path.exists():
            print(f"[tokenizer] Downloading {args.wiki_url} -> {pq_path}")
            download_with_retry(args.wiki_url, pq_path)
        print(f"[tokenizer] Parquet size: {pq_path.stat().st_size // (1024 * 1024)} MiB")
        sentences = extract_sentences_from_wikipedia(pq_path, max_articles=args.max_articles)

    random.shuffle(sentences)
    n_train = min(args.num_train_lines, max(1, len(sentences) - min(args.num_heldout_lines, len(sentences) // 5)))
    train_lines = sentences[:n_train]
    heldout = sentences[n_train : n_train + args.num_heldout_lines]

    train_txt = args.output_dir / "sp_train.txt"
    train_txt.write_text("\n".join(train_lines), encoding="utf-8")
    print(f"[tokenizer] train lines: {len(train_lines)} | heldout: {len(heldout)}")

    prefix_path = args.output_dir / args.model_prefix
    spm.SentencePieceTrainer.train(
        input=str(train_txt),
        model_prefix=str(prefix_path),
        model_type="unigram",
        vocab_size=args.vocab_size,
        byte_fallback=True,
        character_coverage=args.character_coverage,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        user_defined_symbols=["[MASK]"],
    )

    model_path = Path(f"{prefix_path}.model")
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    print(
        f"[tokenizer] Saved {model_path} ({model_path.stat().st_size / 1024:.1f} KiB) | "
        f"vocab={sp.get_piece_size()} | pad_id={sp.pad_id()} | mask_id={sp.piece_to_id('[MASK]')} | "
        f"sha256={sha256_file(model_path)}"
    )

    if heldout:
        total_tok = sum(len(sp.encode(s)) for s in heldout)
        total_chr = sum(len(s) for s in heldout)
        ours_tps = total_tok / len(heldout)
        print(
            f"[tokenizer] Fragmentation on {len(heldout)} heldout sentences: "
            f"tokens/sentence={ours_tps:.2f}, tokens/char={total_tok / max(1, total_chr):.3f}"
        )
        if args.compare_tokenizer:
            from transformers import AutoTokenizer

            ref_tok = AutoTokenizer.from_pretrained(args.compare_tokenizer)
            ref_total = sum(len(ref_tok(s)["input_ids"]) for s in heldout)
            ref_tps = ref_total / len(heldout)
            print(
                f"[tokenizer] Reference ({args.compare_tokenizer}): "
                f"tokens/sentence={ref_tps:.2f} | ratio={ours_tps / max(1e-9, ref_tps):.2f}x"
            )


if __name__ == "__main__":
    main()

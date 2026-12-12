# PicoIntent-JA-90 ベースモデル学習パイプライン（ゼロからの事前学習・汎用蒸留）

本ディレクトリには、`pico-s1s2-router` のベース埋め込みモデル **`PicoIntent-JA-90`**（90,912 パラメータ）を**ゼロから構築する全 3 ステージの学習スクリプト**を収録しています。外部のカスタムリモートコードは一切ダウンロードせず、すべて本リポジトリ内の `pico_s1s2_router.PicoIntentModel` / `PicoIntentForMaskedLM` を使用します。

## 事前準備

```bash
pip install -e ".[pretrain]"
```

## パイプライン全体像

| ステージ | スクリプト | 入力データ | 出力成果物 | 概要 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1** | `train_tokenizer.py` | 日本語 Wikipedia 40,000 記事（既定値；同梱バイナリ生成時の `max_articles` 40k/60k は [models/PROVENANCE.json](../models/PROVENANCE.json) 参照） | `pico_intent_ja_sp.model` | SentencePiece Unigram（`vocab_size=3,072`、`character_coverage=0.98`） |
| **Stage 2** | `pretrain_mlm.py` | 日本語 Wikipedia 60,000 文 | `pico_intent_ja_90_mlm_base.safetensors` | `PicoIntentForMaskedLM`（127,146 パラメータ）のゼロからの MLM 事前学習 |
| **Stage 3** | `distill_general.py` | JSNLI + 教師モデル (`cl-nagoya/ruri-v3-310m`) | `pico_intent_ja_90.safetensors` | コサイン蒸留＋バッチ内対照学習による汎用 1024 次元埋め込みモデル化 |
| **Stage 4** | `experiments/reproduce_s1s2_dreaming.py` | 上記成果物を `./models/` へ配置 | S1/S2 カートリッジ（~701 KiB） | Nightly Dreaming（Tx-1/Tx-2 ＋ 境界カナリアゲート）によるドメイン自己改善 |

## 実行例（GPU 環境推奨）

```bash
# Stage 1: SentencePiece トークナイザー学習
PYTHONPATH=src python3 training/train_tokenizer.py \
  --output-dir ./work/stage1_tok \
  --max-articles 40000 \
  --character-coverage 0.98

# Stage 2: ゼロからの MLM 事前学習
PYTHONPATH=src python3 training/pretrain_mlm.py \
  --tokenizer ./work/stage1_tok/pico_intent_ja_sp.model \
  --output-dir ./work/stage2_mlm

# Stage 3: 汎用埋め込み蒸留（教師: cl-nagoya/ruri-v3-310m）
PYTHONPATH=src python3 training/distill_general.py \
  --tokenizer ./work/stage1_tok/pico_intent_ja_sp.model \
  --base-weights ./work/stage2_mlm/pico_intent_ja_90_mlm_base.safetensors \
  --output-dir ./work/stage3_distill

# Stage 4: ./models/ へ配置して S1/S2 自己改善検証を実行
mkdir -p ./models
cp ./work/stage1_tok/pico_intent_ja_sp.model ./models/pico_intent_ja_sp.model
cp ./work/stage3_distill/pico_intent_ja_90.safetensors ./models/pico_intent_ja_90.safetensors
PYTHONPATH=src python3 experiments/reproduce_s1s2_dreaming.py --model-dir ./models
```

> ONNX FP32 モデル（`pico_intent_ja_90_general_fp32.onnx`）もあわせて再生成する場合は、`export_pico_intent_onnx_fp32`（`src/pico_s1s2_router/onnx_embedder.py`）または `save_s1s2_cartridge(..., export_onnx=True)` を実行してください。

> **パディング仕様に関する注意**: Stage 3 の汎用蒸留では GPU スループットのためミニバッチパディングを行いますが、Stage 4（Nightly Dreaming）および推論時（`PicoIntentEmbedder` / `OnnxPicoIntentEmbedder`）では `batch=1` 非パディング推論を用いることで、Depthwise Conv1d に起因するパディング長ドリフトを完全に排除しています。

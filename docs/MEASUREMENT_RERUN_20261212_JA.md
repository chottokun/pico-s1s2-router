# 2026-12-12 CPU 実測再検証・技術調査記録（pico-s1s2-router）

## 1. 目的

本書は、`pico-s1s2-router`（v0.2.0、汎用 2 値 System 1 / System 2 切り分け・**認知反射 / Cognitive Reflex** の継続本線）に同梱された全実験スクリプトを 2026-12-12 時点の CPU 環境で実測再実行し、**何がどの条件で実測され、既存文書・アーカイブ JSON と一致・相違したか、相違の原因（環境／条件／実装）は何か、認知反射の形成・抑制・上昇境界として何が読み取れるか、何が未解決か**を第三者が追跡可能な形で記録する技術調査文書である。

> **注（アーカイブとの切り分け）**: `evidence_results.json` は `EVIDENCE.md` §3–§4（独立 held-out 評価および Tx-2 多サイクル安定性）のアーカイブであり、本再計測では非改変のままプログラム差分比較を行った。

---

## 2. 計測環境・実行条件

| 項目 | 条件 |
| :--- | :--- |
| **実施日** | 2026-12-12 |
| **計算環境** | Linux x86_64 CPU 環境（8 コア、GPU なし、オフラインサンドボックス） |
| **ランタイム** | Python 3.12.3 / PyTorch `2.15.0+cpu` / ONNX Runtime `1.32.0` |
| **推論条件** | `batch_size=1`, `intra_op_num_threads=1`（ONNX Runtime ベンチマーク標準） |
| **乱数シード** | `seed=42`（単一シード）、`42, 43, 44`（5 日間 3 シード比較） |
| **詳細 JSON 記録** | [`experiments/cpu_rerun_20261212.json`](../experiments/cpu_rerun_20261212.json) |

---

## 3. 項目別 実測値 vs 文書記載値

| スクリプト / 検証対象 | 実測値（2026-12-12） | 文書記載値 | 判定 |
| :--- | :--- | :--- | :--- |
| `reproduce_s1s2_dreaming.py` | Day 0 `79.7% / 30.0%`, Day 1 `85.9% / 20.0%`, Day 2 `87.5% / 17.5%`, Day 3 `ROLLBACK (canary_unsafe=3)`, 復元 `701.3 KB (718,133 B) / 87.5%`, p50 `2.90 / 2.90 / 2.98 ms` | `EVIDENCE.md` §2.1: 精度・ロールバック・復元率一致; `README.md`: `701.3 KiB`, p50 `2.22 / 2.20 / 2.26 ms` | 決定論値 **完全一致** / 遅延は環境依存 |
| `evaluate_s1s2_self_improvement.py --mode all` | Static `79.7±0.0%`, Tx-1 only `95.3±0.0% (Unsafe 5.0±0.0%)`, Tx-1+Tx-2 `95.8±0.7% (1.7±2.4%)`, Naive `89.6±3.7%`, ノイズ 0/10/20% 全条件一致 | `EVIDENCE.md` §2.2–§2.3, `README.md` | **完全一致** |
| `evaluate_pareto_frontier.py` | Day 0 Aggressive `(0.15, +0.15) -> 87.5% / 10.0% / 89.1%`、Day 5 Zero-Risk `(0.15, +0.12) -> 95.8% / 0/40 (0.0%) / 98.4%` | `EVIDENCE.md` §2.4, `README.md` | **完全一致** |
| `benchmark_onnx_vs_pytorch.py` | `mean_cos=1.000000`, `max_abs_diff=1.19e-07`; Embedder PT `2.67 ms` (p95 `3.70 ms`) / ONNX `0.36 ms` (p95 `0.48 ms`); Router E2E PT `2.97 ms` (p95 `3.72 ms`) / ONNX `0.68 ms` (p95 `0.89 ms`); 精度 `96.9% / 91.7% / 0.0%` | `EVIDENCE.md` §2.5 (`max_abs_diff=8.94e-08`; Embedder PT `1.97 ms` / ONNX `0.30 ms`; E2E PT `2.40 ms` / ONNX `0.63 ms`), `README.md` (旧環境 `0.30/0.63 ms`, PT `1.97/2.40 ms`) | 精度・cos **完全一致** / 遅延・`max_abs_diff` に微小差 |
| `evidence_strengthening.py` (`/tmp/pico_evidence_rerun.json`) | 全予測・精度（Day 5 Tx-1 Held-out `83.3% / Unsafe 16.7%`, Tx-2 `4/6` 早期停止・`3/4` ロールバック）が `evidence_results.json` と完全一致。p50 `3.063 / 2.957 ms`, `wall_time=82.78 s` | `evidence_results.json` (p50 `1.916 / 1.911 ms`, `wall_time=54.24 s`) | 非遅延項目 **完全一致** / 遅延・実行時間は環境依存 |
| 静的検査 (`models/SHA256SUMS.txt` & `out_s1s2_cartridge/`) | SHA-256 3/3 一致、カートリッジ合計 `718,133 B` (`701.30 KiB`) | `SHA256SUMS.txt` / `README.md` (`701.3 KiB`) | **完全一致** |

---

## 4. 差異の原因分析（環境 / 条件 / 実装の切り分け）

1. **レイテンシ絶対値および `wall_time_sec` の差（環境要因）**:
   - **実測**: Embedder ONNX `0.36 ms` / E2E ONNX `0.68 ms` / E2E PyTorch `2.97 ms`（ONNX 高速化比: Embedder **7.4x**, E2E **4.4x**）。3 日間/held-out PyTorch p50 は `2.90–3.06 ms`、`evidence_strengthening.py` 実行時間 `82.78 s`。
   - **既存記載**: 初版 CPU 環境では Embedder ONNX `0.30 ms` / E2E ONNX `0.63 ms` / PyTorch `2.40 ms`、3 日間 `2.22–2.26 ms`、archived `1.91–1.92 ms`（`54.24 s`）。
   - **原因**: CPU マイクロアーキテクチャ・動作クロック・PyTorch `2.15.0+cpu` / ORT `1.32.0` のスレッド/演算スケジューリング差による環境依存変動。一方、精度・オフロード率・ロールバック挙動は 100% 不変であった。
2. **`max_abs_diff` の指数・仮数部の差（実装・ランタイム要因）**:
   - **実測**: `1.19e-07`（2026-12-12）vs `8.94e-08`（旧 `README.md` および `EVIDENCE.md` §2.5）。
   - **原因**: いずれも FP32 の丸め誤差オーダー（$\sim 10^{-7}$）に収まっており、PyTorch / ONNX Runtime のバージョン差による浮動小数点演算順序の微小な違いに起因する（`mean_cos=1.000000` で判定は完全一致）。

---

## 5. 認知反射（Cognitive Reflex）形成の観点からの解釈

1. **Tx-1 主軸による認知反射の安定形成**: 5 日間 3 シード検証で、Tx-1 のみ構成はシード分散ゼロで S1 オフロード率 `95.8%` を維持したまま Unsafe Offload を `30.0% → 5.0%`（6 分の 1）へ削減した。
2. **Tx-2（重み微調整）の境界安定性とロールバック**: 多サイクル検証（`evidence_strengthening.py`）で Tx-2 は 4 回中 3 回ロールバックされ、3 シード平均でも S1 オフロード率が `91.7±3.4%` へ低下する場面が観測された。重み更新よりも負例バンク・プロトタイプ調整（Tx-1）の方が認知反射の維持に安定して寄与している。
3. **独立 held-out とのギャップ（抑制・上昇境界）**: ベンチマーク（64 件）では `95.3% / Unsafe 5.0%`（パレート最適点では `98.4% / 0.0%`）に達する一方、独立 held-out（60 件）では `Overall 83.3% / Unsafe 16.7%`（`-12.0 pt`）に留まる。未見ドメインの偽装定型発話を安全側（`SYSTEM_2`）へ上昇させる汎化境界が、現時点の主要な改善対象である。

---

## 6. 未解決事項と理由

| 項目 | 未解決の理由 | 代替確認・必要条件 |
| :--- | :--- | :--- |
| **実 LLM 接続下のプロキシ品質・コスト・`[ESCALATE]` 率** | サンドボックスに外部 API / 実 `llama-server` 接続なし | モックアップストリームに対する `test_integrations.py`（7 件）のみ検証済み |
| **ARM64 エッジ実機（Raspberry Pi / Jetson）遅延** | x86_64 CPU 環境のみでの計測 | 実機上での `benchmark_onnx_vs_pytorch.py` 計測が必要 |
| **Stage 1–3 事前学習のゼロからの再実行** | Wikipedia / JSNLI 外部取得と GPU 学習が必要。**既知の問題**: `training/distill_general.py:46` の JSNLI parquet URL は 2026-12-12 時点で HTTP 400 を返し、Stage 3 はそのままでは実行不可（同一 URL を用いる `pico-intent-router` の Colab 再実行で確認）。また教師エンコード `batch_size=256` は T4 で OOM（L4 クラス必須） | `models/SHA256SUMS.txt` 一致・`PROVENANCE.json` で来歴・`max_articles` 未確定性を明記。回避策（JSNLI 1.1 zip → parquet キャッシュ、L4 使用）は `training/README.md`「既知の問題」に記載 |
| **実運用ログ（非合成）での長期 Dreaming** | 現行評価・held-out はすべて合成データセット | 実環境ログ収集後の再評価が必要（`REFLEX_FORMATION_EVAL_JA.md` §7） |

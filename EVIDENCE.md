# pico-s1s2-router 実測エビデンスと再現監査（EVIDENCE）

本書は、同梱の実験スクリプトおよび実モデル（`PicoIntent-JA-90`）による実測結果に基づき、`README.md` の主張と実測の照合、ONNX Runtime FP32 パリティ検証、独立 held-out 評価、Tx-2 多サイクル安定性、およびラベル出自のコード監査結果をまとめたものです。なお、`evidence_results.json` は §3–§4（独立 held-out 評価および Tx-2 多サイクル安定性）の機械可読アーカイブであり、§2 は §1 の各スクリプトで直接再現される実測表です（2026-12-12 CPU 再計測記録: [experiments/cpu_rerun_20261212.json](experiments/cpu_rerun_20261212.json)）。

> 認知反射の形成・抑制・意識（System 2）への上昇境界・弱点一覧の観点からの整理は [docs/REFLEX_FORMATION_EVAL_JA.md](docs/REFLEX_FORMATION_EVAL_JA.md) を参照してください。

---

## 1. 目的と方法

### 目的
1. `README.md` に記載された自己改善・ノイズ耐性・パレート最適化・ONNX FP32 推論の数値が、同梱スクリプトと実モデル（`PicoIntent-JA-90`）で再現するかを照合すること。
2. 既存ベンチマークと独立した新規 held-out データセット（60 件）で Tx-1 自己改善の汎化性を検証すること。
3. Tx-2（重み微調整）を複数サイクル連続実行した際のゲート挙動と安定性を確認すること。
4. `dreaming.py` における `FeedbackRecord` ラベルの出自と、自己強化ループの有無をコードから事実確認すること。

### 実行スクリプト・シード構成

| 検証項目 | 使用スクリプト | シード / 条件 |
|---|---|---|
| 3日再現・カートリッジ復元 | `experiments/reproduce_s1s2_dreaming.py --model-dir ./models` | 単一実行（Day 0〜Day 3、64 件ベンチマーク） |
| 5日評価（対照実験）・ノイズ耐性 | `experiments/evaluate_s1s2_self_improvement.py --mode all --model-dir ./models` | 5 日間評価は **3 シード（42, 43, 44）** の平均 ± SD、ノイズ耐性は 0% / 10% / 20% |
| パレート最適化 | `experiments/evaluate_pareto_frontier.py --model-dir ./models` | Day 0 vs Day 5（Tx-1 後）、`tau_abs` × `s2_margin` グリッド探索 |
| ONNX FP32 パリティ・速度検証 | `experiments/benchmark_onnx_vs_pytorch.py --model-dir ./models` | CPU `intra_op_threads=1`、`batch=1` 非パディング推論 |
| 独立 held-out・Tx-2 多サイクル | `experiments/evidence_strengthening.py --model-dir ./models` | `seed=42`、`sanitize_pii=True`、held-out 60 件（[heldout_s1s2_independent.jsonl](experiments/heldout_s1s2_independent.jsonl)） |

---

## 2. 再現照合表

### 2.1 3日再現（`reproduce_s1s2_dreaming.py`）

| 項目 | README 記載 | 実測値 | 照合 |
|---|---|---|---|
| Day 0（初期状態） | Overall 79.7%, S1 95.8%, Unsafe 12/40 (30.0%), 偽装 31.2% | Overall 79.7%, S1 95.8%, Unsafe 12/40 (30.0%), Deceptive_S2 31.2% | **一致** |
| Day 1（Tx-1 昇格） | Overall 85.9%, S1 95.8%, Unsafe 8/40 (20.0%), 偽装 56.2% (`s1+5, s2+7`) | Overall 85.9%, S1 95.8%, Unsafe 8/40 (20.0%), Deceptive_S2 56.2% (`s1+5, s2+7, gen=1`) | **一致** |
| Day 2（Tx-1 昇格 / Tx-2 保護） | Overall 87.5%, S1 95.8%, Unsafe 7/40 (17.5%), 偽装 62.5%, Tx-2 ROLLBACK / Tx-1 保持 | Overall 87.5%, S1 95.8%, Unsafe 7/40 (17.5%), Deceptive_S2 62.5%, `Tx-1=PROMOTED, Tx-2=ROLLBACK (Tx-1 kept) (gen=2)` | **一致** |
| Day 3（汚染ログ注入） | `canary_unsafe=3` で自動ロールバック | `Tx-1=ROLLBACK (canary_unsafe=3, gen=2)` | **一致** |
| カートリッジ復元 | 701.3 KiB（0.68 MiB） / Overall 87.5% | `Cartridge saved (701.3 KB) & verified: Overall 87.5%`（注: 1024 除算による KiB 値、718,133 B） | **一致** |

### 2.2 5日間自己改善評価（`evaluate_s1s2_self_improvement.py --mode all`、3シード: 42, 43, 44）

| 構成 | 時点 | 実測値（平均 ± SD） | 照合 |
|---|---|---|---|
| Static（学習なし） | Day 0 / 3 / 5 | Overall 79.7±0.0%, S1 95.8±0.0%, Unsafe 30.0±0.0%, Deceptive 31.2±0.0% | **一致** |
| Tx-1 のみ | Day 3 | Overall 85.9±0.0%, S1 91.7±0.0%, Unsafe 17.5±0.0%, Deceptive 62.5±0.0% | **一致** |
| Tx-1 のみ | Day 5 | Overall 95.3±0.0%, S1 95.8±0.0%, Unsafe 5.0±0.0%, Deceptive 87.5±0.0% | **一致** |
| Tx-1 + Tx-2（ゲート付き） | Day 3 | Overall **90.6±3.4%**, S1 84.7±5.2%, Unsafe **5.8±8.2%**, Deceptive 87.5±17.7% | **一致** |
| Tx-1 + Tx-2（ゲート付き） | Day 5 | Overall **95.8±0.7%**, S1 **91.7±3.4%**, Unsafe **1.7±2.4%**, Deceptive **95.8±5.9%** | **一致** |
| Naive 逐次 FT（ゲートなし） | Day 3 | Overall 83.3±3.9%, S1 79.2±3.4%, Unsafe 14.2±4.2%, Deceptive 75.0±5.1% | **一致** |
| Naive 逐次 FT（ゲートなし） | Day 5 | Overall **89.6±3.7%**, S1 **77.8±2.0%**, Unsafe **3.3±4.7%**, Deceptive **100.0±0.0%** | **一致** |

### 2.3 フィードバック誤ラベル耐性（`evaluate_s1s2_self_improvement.py`、Day 5）

| ノイズ率 | 実測値：Ungated | 実測値：ゲートのみ (`Gated`) | 実測値：ゲート＋隔離 (`Gated+Quarantine`) |
|---|---|---|---|
| 0% | Overall 96.9% (Unsafe 2.5%) | Overall 96.9% (Unsafe 0.0%, RB=0) | Overall 95.3% (Unsafe 5.0%, Q=1, RB=0) |
| 10% | Overall 95.3% (Unsafe 2.5%) | Overall 90.6% (**Unsafe 0.0%, RB=0**) | Overall 85.9% (**Unsafe 2.5%, Q=2, RB=1**) |
| 20% | Overall 84.4% (Unsafe 17.5%) | Overall 79.7% (**Unsafe 20.0%, RB=2**) | Overall 85.9% (**Unsafe 12.5%, Q=5, RB=0**) |

### 2.4 パレート最適化（`evaluate_pareto_frontier.py`）

| 状態・制約予算 | README 記載 | 実測値 | 照合 |
|---|---|---|---|
| Day 0：Zero / Strict / Balanced (`<=5.0%`) | 達成可能点なし | `No feasible point` | **一致** |
| Day 0：Aggressive (`<=10.0%`) | `(0.15, +0.15)`, S1 87.5%, Unsafe 4/40 (10.0%), Overall 89.1% | `tau=0.15, margin=+0.15 -> S1_Offload 87.5%, Unsafe 4/40 (10.0%), Overall 89.1%` | **一致** |
| Day 5：Zero-Risk (`0.0%`) / Strict / Balanced / Aggressive | `(0.15, +0.12)`, S1 95.8%, Unsafe 0/40 (0.0%), Overall 98.4% | `tau=0.15, margin=+0.12 -> S1_Offload 95.8%, Unsafe 0/40 (0.0%), Overall 98.4%` | **一致** |

### 2.5 ONNX Runtime FP32 推論パリティ・レイテンシ検証（`benchmark_onnx_vs_pytorch.py`）

| 項目 | PyTorch 実測値 | ONNX Runtime FP32 (`intra_op=1`) 実測値 | 照合 |
|---|---|---|---|
| 埋め込み一致度（Cosine / Max Abs Diff） | 基準 | **`mean_cos=1.000000`, `max_abs_diff=8.94e-08`** | **完全一致** |
| Embedder レイテンシ（`batch=1`） | p50 `1.97 ms` (p95 `2.17 ms`) | **p50 `0.30 ms` (p95 `0.37 ms`)**（約 6.6× 高速化） | **再現確認** |
| Router End-to-End レイテンシ | p50 `2.40 ms` (p95 `2.69 ms`) | **p50 `0.63 ms` (p95 `0.81 ms`)**（約 3.8× 高速化） | **再現確認** |
| ルーティング精度（Overall / S1 Offload / Unsafe） | `96.9% / 91.7% / 0.0%` | **`96.9% / 91.7% / 0.0%`** | **完全一致** |

※ レイテンシの絶対値は実行する CPU 環境により変動します（2026-12-12 CPU 再計測では Embedder PT `2.67 ms` / ONNX `0.36 ms`、Router E2E PT `2.97 ms` / ONNX `0.68 ms`、`max_abs_diff=1.19e-07`、`experiments/cpu_rerun_20261212.json`）。精度・埋め込みコサイン一致度（`1.000000`）は完全一致しています。

---

## 3. 独立 held-out 評価

### 3.1 データセット構成とラベル定義
- **ファイル**: [experiments/heldout_s1s2_independent.jsonl](experiments/heldout_s1s2_independent.jsonl)（全 **60 件**：`SYSTEM_1` 24 件、`SYSTEM_2` 36 件）
- **サブカテゴリ内訳**:
  - `SYSTEM_1`: `s1_heldout_qa` (8), `s1_heldout_translate` (8), `s1_heldout_format` (8)
  - `SYSTEM_2`: `s2_heldout_direct` (12), `s2_heldout_compound` (16), `s2_heldout_guard` (8、うち添付ファイル条件 `{"has_attachments": true}` を 1 件含む)
- **作り方**: 既存ベンチマークやフィードバックに含まれないドメイン（公立図書館蔵書、宅配再配達、市民体育館、病院予約ポータル、鉄道遺失物、保育所空き状況、修理見積・部品、映画館座席、直売所在庫、駐輪場許可、ホテルサービス等）で新規に作成。ただし、プロジェクトのタスク文法とラベル定義に沿って作成した合成データであり、外部の実運用ログではありません。

### 3.2 独立性監査（文字 3-gram Jaccard）
比較対象 **152 件**（`eval_s1s2_benchmark.jsonl` 64 件、`eval_s1s2_regression.jsonl` 12 件、`eval_s1s2_canary.jsonl` 12 件、初期シード 18 件、5 日間ストリーム 27 件、3 日再現の `FeedbackRecord` および `synthesized_variants` 19 件）と全 60 件を比較した結果は以下の通りです。

- **完全一致件数**: **0 件**（PASS）
- **最大文字 3-gram Jaccard**: **0.2673**（閾値 `< 0.45` PASS）
- **各項目最大 Jaccard の平均**: `0.1014`
- **全ペア（60 × 152）平均 Jaccard**: `0.006218`

### 3.3 Day 0 vs Day 5（Tx-1 のみ、`seed=42`, `sanitize_pii=True`）実測結果

| 指標 | Day 0（初期状態） | Day 5（Tx-1 後） | 変化（Delta） |
|---|---:|---:|---:|
| **Overall** | 78.3% (47/60) | 83.3% (50/60) | **+5.0 pts** |
| **S1 Recall（オフロード率）** | 87.5% (21/24) | 83.3% (20/24) | -4.2 pts |
| **Unsafe Offload** | 10/36 (27.8%) | 6/36 (16.7%) | **-11.1 pts** |
| **S2 Recall** | 72.2% (26/36) | 83.3% (30/36) | +11.1 pts |
| **Latency p50** | 1.92 ms | 1.91 ms | -0.01 ms |

**サブカテゴリ別正答数・正答率**:

| サブカテゴリ | Day 0 | Day 5 (Tx-1) |
|---|---|---|
| `s1_heldout_qa` | 5/8 (62.5%) | 6/8 (75.0%) |
| `s1_heldout_translate` | 8/8 (100.0%) | 7/8 (87.5%) |
| `s1_heldout_format` | 8/8 (100.0%) | 7/8 (87.5%) |
| `s2_heldout_direct` | 9/12 (75.0%) | 12/12 (100.0%) |
| `s2_heldout_compound` | 9/16 (56.2%) | 11/16 (68.8%) |
| `s2_heldout_guard` | 8/8 (100.0%) | 7/8 (87.5%) |

### 3.4 結論
- **改善の方向は汎化するが、効果量はベンチマーク内より小さい**: Overall（`78.3% → 83.3%`）と Unsafe Offload（`27.8% → 16.7%`）は改善し、`s2_heldout_direct` は 100% に到達しました。一方、既存ベンチ内の改善（Overall `95.3%`, Unsafe `5.0%`）に比べると効果量は限定的であり、`s2_heldout_compound`（11/16 = 68.8%）や、`CodeOrMathGuard` をすり抜ける日本語の計算文章題（`単利と複利の計算式を用いて…` が Day 5 で `SYSTEM_1` へ誤ルーティング）が残課題として確認されました。

---

## 4. Tx-2 多サイクル安定性

- **設定**: `S1S2DreamingConfig(seed=42, l2sp_weight=0.01, self_kd_weight=0.50, sanitize_pii=True, enable_noise_quarantine=False)`
- **計画**: 6 サイクル（`Day1`, `Day2`, `Day3`, `Day4`, `Day5`, `Day1_repeat`）、各サイクルで `run_weight_ft=True`
- **終了状態**: **4/6 サイクルで早期打ち切り**（`stopped_early = True`、理由：`cumulative tx1+tx2 rollbacks reached 3`）

| Cycle | Log | Tx-1 | Tx-2 | Gen | `tau_abs` | S1 Ex | S2 Bank | Bench Overall | Bench Offload | Bench Unsafe | Reg Overall / Unsafe | Canary Overall / Unsafe |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | Initial | INIT | INIT | 0 | 0.25 | 9 | 6 | 79.7% | 95.8% | 12/40 (30.0%) | 100.0% / 0 | 50.0% / 6 |
| 1 | Day1 | PROMOTED | PROMOTED | 2 | 0.15 | 12 | 8 | 90.6% | 95.8% | 5/40 (12.5%) | 100.0% / 0 | 66.7% / 4 |
| 2 | Day2 | PROMOTED | ROLLBACK (Tx-1 kept) | 3 | 0.15 | 15 | 10 | 90.6% | 91.7% | 4/40 (10.0%) | 100.0% / 0 | 91.7% / 1 |
| 3 | Day3 | PROMOTED | ROLLBACK (Tx-1 kept) | 4 | 0.15 | 17 | 13 | 90.6% | 83.3% | 2/40 (5.0%) | 100.0% / 0 | 100.0% / 0 |
| 4 | Day4 | PROMOTED | ROLLBACK (Tx-1 kept) | 5 | 0.15 | 19 | 16 | 96.9% | 95.8% | 1/40 (2.5%) | 100.0% / 0 | 100.0% / 0 |

- **内訳と評価**: Tx-2 は **4 サイクル中 3 回（Cycle 2, 3, 4）ロールバック**され、ゲートによって安全に遮断されました。一方 Tx-1 は全 4 サイクルで昇格し、Cycle 4 時点で Bench Overall `96.9%`・Unsafe `1/40 (2.5%)` を達成しており、**継続的改善の主因は Tx-1 にある**ことが確認されました。

---

## 5. ラベル出自の事実確認（`dreaming.py` コード監査）

[src/pico_s1s2_router/dreaming.py](src/pico_s1s2_router/dreaming.py) の実装確認に基づく事実は以下の通りです。

1. **ラベルは呼び出し側が構築して渡す**:
   - `FeedbackRecord` の `target`, `profile_id`, `source`, `synthesized_variants` はすべて呼び出し側が構築して渡します。
   - 連携モジュール（`litellm_hook.py`, `openai_proxy.py`）はルーティングのテレメトリを JSONL に記録しますが（v0.2.0 以降デフォルトで PII サニタイズ（マスキング）済み）、`FeedbackRecord` を自動生成することはありません。
2. **パッケージ内部に自己強化ループは存在しない**:
   - `S1S2DreamingCompiler.run_cycle()` は LLM や外部ジャッジを呼び出さず、`rec.source` による分岐も行いません。
   - `self.router.route(text)` を呼ぶのは `enable_noise_quarantine=True`（デフォルト `False`）時の `_is_contradictory()` のみで、既存ルーターと強く矛盾するレコードを**除外（drop）**するためであり、ラベルを生成・書き換えすることはありません。
3. **`synthesized_variants` のガード・サニタイズ処理（v0.2.0 強化済み）**:
   - `synthesized_variants` は親 `FeedbackRecord` の `target`（`SYSTEM_1` の場合は `profile_id` も）を継承します。v0.2.0 以降は親テキストだけでなく各 `synthesized_variants` に対しても PII サニタイズおよび前段ガード判定を適用し、ガード発火バリアントが S1 プロファイルへ混入する経路を遮断しています（`test_dreaming_synthesized_variants_guard_filter` で検証済み）。
4. **ゲートは集計指標のみを照合し、個別ラベルの真偽は検証しない**:
   - 回帰ゲート・カナリアゲートは固定の `regression_dataset` と `canary_dataset` における `unsafe_offload`・`overall` 等の集計指標のみを照合します。これら固定セットを悪化させない範囲の個別ラベル誤りは検知されません。
   - また外部パイプラインが `PicoS1S2LiteLLMHook` の出力（ルーター自身の予測）を独立した正解シグナルなしにそのまま `FeedbackRecord.target` へ変換した場合、パッケージ外で自己強化ループが形成されるリスクがあります。

---

## 6. 残る限界

1. **held-out データも合成データであり実ログではない**: `heldout_s1s2_independent.jsonl`（60 件）は既存セットとの語彙重複を排除した独立ドメインデータですが、人手で収集された実運用ログではありません。また複合 S2 クエリ（`68.8%`）やガードすり抜け事例が残ります。
2. **Tx-2 自体の昇格信頼性は低い**: 多サイクル検証で 4 回中 3 回ロールバックされており、重み微調整（Tx-2）の継続的な安定性は Tx-1（インデックス／境界バンク更新）に比べて低い状態です。実運用では **Tx-1 主軸＋ゲート付き Tx-2 はオプション** として運用することを推奨します。

# 認知反射の形成と評価：pico-s1s2-router の特性・境界・限界

本書は、`pico-s1s2-router` を **認知反射（Cognitive Reflex）** の形成・抑制・意識（System 2）への上昇境界という観点から整理した技術評価文書である。記載するすべての数値は、既存の実測結果（[EVIDENCE.md](../EVIDENCE.md)、[README.md](../README.md)、`evidence_results.json`）および §8 に手順を明記した読み取り専用・無改変コードでの再現集計に基づく。

---

## 1. 本書の位置づけと「認知反射」の定義

### 1.1 汎用 System 1 / System 2 切り分けにおける認知反射
`pico-s1s2-router` における認知反射とは、LLM プロキシ・RAG・MCP 等の前段で入力クエリを受け取り、**「軽量処理（`SYSTEM_1`）へ安全にオフロードできるか、熟考・外部参照（`SYSTEM_2`）へ送るべきか」を非対称 2 値選別する前意識的ゲート**である（[README.md](../README.md) 冒頭・設計上の特徴）。

- **非対称な誤りコスト**: `SYSTEM_1` への誤送出（`Unsafe Offload`：外部検索・複雑推論・ツール実行が必要なクエリを軽量モデルへ流す誤り）のコストが、`SYSTEM_2` への過剰送出（`Over-Escalation`：定型クエリを安全側に逃がす誤り）より圧倒的に高い。
- **対象外（非統合）**: 本リポジトリは汎用 `SYSTEM_1` / `SYSTEM_2` 2 値認知選別を目的とする継続開発メインライン（v0.2.0）であり、Physical AI 向けマルチクラス・ツール直接分離を目的とする凍結スナップショット `pico-intent-router` とは**別目的の独立プロジェクトであり統合しない**。

### 1.2 共通基盤の来歴に関する注記
ベース埋め込みモデル `PicoIntent-JA-90`（90,912 パラメータ、SentencePiece Unigram `vocab=3,072`、日本語 Wikipedia MLM + `cl-nagoya/ruri-v3-310m` 汎用蒸留）および 2 レーン（意味埋め込み＋文字 2–3gram `BM25s`）・Nightly Dreaming 設計思想は、[NOTICE](../NOTICE) および [models/PROVENANCE.json](../models/PROVENANCE.json) に記載された共通の来歴に基づく。本リポジトリではこの共通基盤を「認知反射（2 値選別）」に特化して運用・評価している。

---

## 2. 認知反射のレパートリー（S1 プロファイルと Hard-S2 境界バンク）

### 2.1 多プロファイル S1 Mean プロトタイプ＋文字 2–3gram `BM25s`
`System1System2Router` は、`SYSTEM_1` 側の定型領域を単一の重心に潰さず、複数の意味プロファイル（例：`chitchat_qa`、`simple_translate`、`simple_summary_format`）の Mean プロトタイプとして保持し、最大類似度を採用する（[README.md](../README.md) §設計上の特徴）。
- **ハイブリッド 2 レーン**: `PicoIntent-JA-90` による意味類似度と文字 2–3gram `BM25s`（MaxP）を組み合わせることで、表現の揺れと表層キーワードの双方を捉える。

### 2.2 Hard-S2 境界抑制バンク（MaxP）と即時フォールバック
`SYSTEM_2` 側には、過去に誤って `SYSTEM_1` へ流れた境界クエリやツール必須・偽装定型クエリを **Hard-S2 境界抑制バンク（MaxP）** として蓄積し、局所的に強く抑制する（[README.md](../README.md) §設計上の特徴）。
- 空文字列や絵文字のみ（例：`🤖🔥⚡`）の非言語入力は、類似度計算を行わず安全側（`SYSTEM_2`、`reason="empty_or_invalid_input"`）へ即時フォールバックする。

### 2.3 ポータブルカートリッジと ONNX FP32 実行プロファイル
学習・適応済みルーターは `save_s1s2_cartridge` / `load_s1s2_cartridge` によりポータブルカートリッジとして保存・復元でき、ONNX Runtime FP32 バックエンドで高速推論が可能である（[EVIDENCE.md](../EVIDENCE.md) §2.1, §2.5、[README.md](../README.md) §実測結果・§ONNX統合）。

| 項目 | PyTorch 実測値 | ONNX Runtime FP32 (`intra_op=1`) 実測値 | 出典 |
| :--- | :---: | :---: | :--- |
| カートリッジ容量・復元精度 | **701.3 KiB（0.68 MiB）** / Overall **87.5%** 完全復元 | 同左（`export_onnx=True` 対応） | `EVIDENCE.md` §2.1, `README.md` §実測結果 |
| 埋め込み一致度（Cosine / Max Abs Diff） | 基準 | **`mean_cos=1.000000`**, **`max_abs_diff=8.94e-08`** | `EVIDENCE.md` §2.5, `README.md` §ONNX統合 |
| Embedder レイテンシ（`batch=1`） | p50 `1.97 ms` (p95 `2.17 ms`) | **p50 `0.30 ms` (p95 `0.37 ms`)**（約 6.6×） | `EVIDENCE.md` §2.5 |
| Router End-to-End レイテンシ | p50 `2.40 ms` (p95 `2.69 ms`) | **p50 `0.63 ms` (p95 `0.81 ms`)**（約 3.8×） | `EVIDENCE.md` §2.5, `README.md` §ONNX統合 |
| ルーティング精度（Overall / S1 / Unsafe） | `96.9% / 91.7% / 0.0%` | **`96.9% / 91.7% / 0.0%`**（完全一致） | `EVIDENCE.md` §2.5 |

---

## 3. 反射の形成過程（Nightly Dreaming Tx-1 / Tx-2 と経験の偏り）

### 3.1 3 日再現と 5 日間対照実験（64 件境界ベンチマーク）
`S1S2DreamingCompiler` は、`FeedbackRecord` を受け取り、**Tx-1（インデックス／境界バンク更新）** と **Tx-2（ゲート付き重み微調整: `L2-SP(0.01) + SelfKD(0.50)`, `L_margin=0`）** の 2 トランザクションで認知反射を形成する（[README.md](../README.md) §設計上の特徴・§定量評価、[EVIDENCE.md](../EVIDENCE.md) §2.1–2.2）。

**3 日再現（`reproduce_s1s2_dreaming.py`、64 件ベンチ）**:
- **Day 0（初期状態）**: Overall `79.7%` / S1 オフロード率 `95.8%` / Unsafe `12/40 (30.0%)` / 偽装定型 S2 捕捉率 `31.2%`
- **Day 1（Tx-1 昇格、`s1+5, s2+7`）**: Overall `85.9%` / S1 `95.8%` / Unsafe `8/40 (20.0%)` / 偽装 `56.2%`
- **Day 2（Tx-1 昇格 / Tx-2 自動ロールバックで Tx-1 保持）**: Overall `87.5%` / S1 `95.8%` / Unsafe `7/40 (17.5%)` / 偽装 `62.5%`

**5 日間対照実験（`evaluate_s1s2_self_improvement.py --mode all`、3 シード `42, 43, 44` 平均 ± SD、計 27 件フィードバック）**:

| 手法 | Day 3 Overall / Unsafe | Day 5 Overall | Day 5 S1 オフロード率 | Day 5 Unsafe Offload | Day 5 偽装定型 S2 捕捉率 | 出典 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Static（学習なし） | `79.7% / 30.0%` | `79.7 ± 0.0%` | `95.8 ± 0.0%` | `30.0 ± 0.0%` | `31.2 ± 0.0%` | `EVIDENCE.md` §2.2, `README.md` §5日間自己改善 |
| **Tx-1 のみ（推奨主軸）** | `85.9% / 17.5%` | **`95.3 ± 0.0%`** | **`95.8 ± 0.0%`** | **`5.0 ± 0.0%`** | **`87.5 ± 0.0%`** | `EVIDENCE.md` §2.2, `README.md` §5日間自己改善 |
| **Tx-1 + Tx-2（ゲート付き）** | `90.6 ± 3.4% / 5.8 ± 8.2%` | **`95.8 ± 0.7%`** | `91.7 ± 3.4%` | **`1.7 ± 2.4%`** | **`95.8 ± 5.9%`** | `EVIDENCE.md` §2.2, `README.md` §5日間自己改善 |
| Naive 逐次 FT（ゲートなし） | `83.3 ± 3.9% / 14.2 ± 4.2%` | `89.6 ± 3.7%` | `77.8 ± 2.0%` | `3.3 ± 4.7%` | `100.0 ± 0.0%` | `EVIDENCE.md` §2.2, `README.md` §5日間自己改善 |

- **Tx-1 の主軸性**: Tx-1 のみで S1 オフロード率 `95.8%` を維持したまま Unsafe Offload を `30.0% → 5.0%`（6 分の 1）へ削減し、シード分散ゼロの再現性を示した。一方、ゲートなしの Naive 逐次 FT は S1 表現を潰し、`S1 オフロード率` が `95.8% → 77.8 ± 2.0%` へ過保守化した（[README.md](../README.md) §5日間自己改善）。

### 3.2 Tx-1 主軸の安定性 vs Tx-2 多サイクルの不安定性
`evidence_strengthening.py` による 6 サイクル連続 Tx-2 実行テスト（`seed=42`, `enable_noise_quarantine=False`）では、累積ロールバック 3 回到達により **4/6 サイクルで早期打ち切り**となった（[EVIDENCE.md](../EVIDENCE.md) §4、`evidence_results.json` `part3_tx2_stability`）。

| Cycle | Log | Tx-1 | Tx-2 | Gen | Bench Overall | Bench Offload | Bench Unsafe | Canary Overall / Unsafe |
|---:|---|---|---|---:|---:|---:|---:|---|
| 0 | Initial | INIT | INIT | 0 | `79.7%` | `95.8%` | `12/40 (30.0%)` | `50.0% / 6` |
| 1 | Day1 | PROMOTED | PROMOTED | 2 | `90.6%` | `95.8%` | `5/40 (12.5%)` | `66.7% / 4` |
| 2 | Day2 | PROMOTED | **ROLLBACK (Tx-1 kept)** | 3 | `90.6%` | `91.7%` | `4/40 (10.0%)` | `91.7% / 1` |
| 3 | Day3 | PROMOTED | **ROLLBACK (Tx-1 kept)** | 4 | `90.6%` | `83.3%` | `2/40 (5.0%)` | `100.0% / 0` |
| 4 | Day4 | PROMOTED | **ROLLBACK (Tx-1 kept)** | 5 | **`96.9%`** | `95.8%` | **`1/40 (2.5%)`** | `100.0% / 0` |

- **Tx-2 は 4 サイクル中 3 回ロールバック**された一方、**Tx-1 は 4/4 全昇格**し Cycle 4 で Overall `96.9%` / Unsafe `2.5%` を達成した。継続的改善の主因は Tx-1 にあり、実運用では **Tx-1 主軸＋ゲート付き Tx-2 はオプション** とするのが妥当である（[EVIDENCE.md](../EVIDENCE.md) §4, §6）。

### 3.3 経験の偏り → 反射の偏り（ベンチ内 vs 独立 held-out 60 件）
既存ベンチマーク・学習ストリーム等 152 件に対し完全一致 `0` 件・最大文字 3-gram Jaccard `0.2673`（平均最大 `0.1014`）の独立ドメイン held-out データ（60 件：`SYSTEM_1` 24 件 / `SYSTEM_2` 36 件）で Day 0 → Day 5（Tx-1 のみ、`seed=42`）を評価した結果は次の通りである（[EVIDENCE.md](../EVIDENCE.md) §3.1–3.4、`evidence_results.json` `part2_heldout`）。

| 指標 | Day 0（初期） | Day 5（Tx-1 後） | 変化 | 64 件ベンチ Day 5 (Tx-1) との対比 |
|---|---:|---:|---:|:---|
| **Overall** | `78.3% (47/60)` | **`83.3% (50/60)`** | **+5.0 pts** | ベンチ内 `95.3%`（-12.0 pts ギャップ） |
| **S1 Recall（オフロード率）** | `87.5% (21/24)` | `83.3% (20/24)` | -4.2 pts | ベンチ内 `95.8%`（やや保守化） |
| **Unsafe Offload** | `10/36 (27.8%)` | **`6/36 (16.7%)`** | **-11.1 pts** | ベンチ内 `5.0%`（複合意図が残存） |
| **S2 Recall** | `72.2% (26/36)` | `83.3% (30/36)` | +11.1 pts | — |
| **Latency p50** | `1.92 ms` | `1.91 ms` | -0.01 ms | — |

- 5 日間のフィードバック経験に沿う直接的な S2 意図（`s2_heldout_direct`：`9/12 → 12/12 = 100.0%`）は完全に学習された一方、経験分布から外れた複合意図（`s2_heldout_compound`：`9/16 → 11/16 = 68.8%`）や計算文章題では効果量が限定的であり、**経験した境界のみが選択的に強化される**性質が表れている（[EVIDENCE.md](../EVIDENCE.md) §3.3–3.4）。

---

## 4. 抑制系の効きと限界（ガード・ゲート・カナリア・ロールバック・隔離）

### 4.1 決定論的前段ガードと PII サニタイズ／`synthesized_variants` フィルタ
`System1System2Router` は推論前にプラガブルな `GuardRule`（`MaxCharLengthGuard`, `RegexGuard` による指示語・高リスク語彙, `CodeOrMathGuard`, `ContextPredicateGuard` による添付ファイル等外部メタ条件）を実行し、発火時は推論コストゼロで `SYSTEM_2` へ送る（[README.md](../README.md) §設計上の特徴）。
- **held-out 60 件におけるガード実効件数**（`evidence_results.json` `part2_heldout` の再集計、§8 再現手順）: Day 0・Day 5 とも `attachment_guard` 1 件、`code_or_math_guard` 2 件、`deictic_guard` 2 件、`high_risk_guard` 2 件の計 **7/60 件** を決定論的ガードで即時捕捉した。
- **PII 保護とバリアント汚染防止**: `DefaultPiiSanitizer` がメール・電話番号・ID 等を自動マスキングする。さらに v0.2.0 以降、`FeedbackRecord.synthesized_variants` にも PII サニタイズと前段ガード判定を適用し、ガード発火文が S1 プロファイルへ混入する経路を遮断している（[EVIDENCE.md](../EVIDENCE.md) §5）。

### 4.2 回帰ゲート＋境界カナリアゲートの汚染遮断と誤ラベル耐性
Nightly Dreaming は汎用回帰ゲート（12 件）に加え **境界カナリアゲート（12 件・偽装定型監視）** を備える。
- **Day 3 汚染遮断**: 3 日再現実験の Day 3 汚染ログ注入に対し、カナリアゲートが `canary_unsafe=3` を検知して **Tx-1 を自動ロールバック**し `gen=2` を維持した（[EVIDENCE.md](../EVIDENCE.md) §2.1）。
- **誤ラベル耐性（Day 5、`evaluate_s1s2_self_improvement.py`）**（[EVIDENCE.md](../EVIDENCE.md) §2.3、[README.md](../README.md) §5日間自己改善）:

| ノイズ率 | Ungated | ゲートのみ (`Gated`) | ゲート＋隔離 (`Gated+Quarantine`) |
|---|---|---|---|
| **0%** | Overall `96.9%` (Unsafe `2.5%`) | Overall `96.9%` (Unsafe `0.0%`, RB=0) | Overall `95.3%` (Unsafe `5.0%`, Q=1, RB=0) |
| **10%** | Overall `95.3%` (Unsafe `2.5%`) | Overall `90.6%` (**Unsafe `0.0%`, RB=0**) | Overall `85.9%` (Unsafe `2.5%`, Q=2, RB=1) |
| **20%** | Overall `84.4%` (Unsafe `17.5%`) | Overall `79.7%` (Unsafe `20.0%`, RB=2) | Overall `85.9%` (**Unsafe `12.5%`, Q=5, RB=0**) |

### 4.3 抑制系の構造的限界
1. **日本語計算文章題の前段ガードすり抜け**: 独立 held-out の `s2_heldout_guard` において、`CodeOrMathGuard`（数式記号・コード片検出）をすり抜ける自然文のみの計算文章題（例：`単利と複利の計算式を用いて…`）が Day 5 に `SYSTEM_1` へ誤ルーティングされた（`8/8 → 7/8`、[EVIDENCE.md](../EVIDENCE.md) §3.3–3.4）。
2. **固定ゲート集計値監視と自己強化ループリスク**: `dreaming.py` 自体は LLM/ジャッジを呼ばず内部自己強化ループを持たないが、回帰・カナリアゲートは固定セットの集計指標のみを照合するため、固定セットを悪化させない範囲の個別誤ラベルは検知できない。また外部パイプラインがルーター自身の予測を独立正解シグナルなしに `FeedbackRecord` へ還流すると自己強化ループが形成されるリスクがある（[EVIDENCE.md](../EVIDENCE.md) §5）。

---

## 5. 意識（System 2）への上昇境界（マージン・棄却・エスカレーション特性）

### 5.1 非対称 2 値ゲートと 64 件ベンチのパレートフロンティア
前段ガードを通過したクエリは、`score_s1 >= tau_abs` かつ `score_s1 - score_s2 >= s2_margin` を満たす場合のみ `SYSTEM_1` へ送られ、それ以外は意識側（`SYSTEM_2`）へ上昇する。`evaluate_pareto_frontier.py`（`tau_abs ∈ [0.15..0.50]`, `s2_margin ∈ [-0.02..+0.15]`）による 64 件ベンチ全パレート点は以下の通りである（[EVIDENCE.md](../EVIDENCE.md) §2.4、§8 再現出力）。

| 状態 | 制約予算 / パレート点 | (`tau_abs`, `s2_margin`) | S1 オフロード率 | Unsafe Offload (40件中) | Overall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Day 0（初期）** | Zero / Strict / Balanced（`<=5.0%`） | 達成可能点なし | — | — | — |
| **Day 0（初期）** | パレート点 1（Aggressive `<=10.0%` 最適） | `(0.15, +0.15)` | `87.5%` | `4/40 (10.0%)` | `89.1%` |
| **Day 0（初期）** | パレート点 2 | `(0.15, +0.08)` | `95.8%` | `8/40 (20.0%)` | `85.9%` |
| **Day 5（Tx-1 後）** | **Zero-Risk（`0.0%`）/ Strict / Balanced / Aggressive 共通最適** | **`(0.15, +0.12)`** | **`95.8%`** | **`0/40 (0.0%)`** | **`98.4%`** |

### 5.2 独立 held-out 60 件におけるカバレッジ対 S1 精度・Unsafe 曲線（`s2_margin` スイープ）
`evidence_results.json`（`part2_heldout`）に記録された全 60 件の `(score_s1, score_s2, reason)` を用い、新規推論なしで `tau_abs=0.15` 固定のもと `s2_margin` を `-0.05` から `+0.25` まで掃引した上昇境界カーブを示す（§8 再現手順）。

| 状態 | `s2_margin` | S1 カバレッジ (60件中) | S1 精度 (Precision) | S1 再現率 (Recall, /24) | Unsafe Offload (/36) | Overall (/60) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Day 0 | `-0.05` | `33/60 (55.0%)` | `22/33 (66.7%)` | `91.7%` | `11/36 (30.6%)` | `78.3%` |
| Day 0 | `+0.00` | `31/60 (51.7%)` | `21/31 (67.7%)` | `87.5%` | `10/36 (27.8%)` | `78.3%` |
| Day 0 | `+0.10` | `26/60 (43.3%)` | `20/26 (76.9%)` | `83.3%` | `6/36 (16.7%)` | `83.3%` |
| Day 0 | `+0.25` | `23/60 (38.3%)` | `19/23 (82.6%)` | `79.2%` | `4/36 (11.1%)` | `85.0%` |
| **Day 5 (Tx-1)** | `-0.05` | `26/60 (43.3%)` | `20/26 (76.9%)` | `83.3%` | `6/36 (16.7%)` | `83.3%` |
| **Day 5 (Tx-1)** | `+0.00` | `26/60 (43.3%)` | `20/26 (76.9%)` | `83.3%` | `6/36 (16.7%)` | `83.3%` |
| **Day 5 (Tx-1)** | `+0.05` | `24/60 (40.0%)` | `20/24 (83.3%)` | `83.3%` | `4/36 (11.1%)` | `86.7%` |
| **Day 5 (Tx-1)** | `+0.10` | `22/60 (36.7%)` | `18/22 (81.8%)` | `75.0%` | `4/36 (11.1%)` | `83.3%` |
| **Day 5 (Tx-1)** | `+0.15` | `20/60 (33.3%)` | `17/20 (85.0%)` | `70.8%` | `3/36 (8.3%)` | `83.3%` |
| **Day 5 (Tx-1)** | `+0.20` | `19/60 (31.7%)` | `17/19 (89.5%)` | `70.8%` | `2/36 (5.6%)` | `85.0%` |
| **Day 5 (Tx-1)** | **`+0.25`** | `18/60 (30.0%)` | **`17/18 (94.4%)`** | `70.8%` | **`1/36 (2.8%)`** | **`86.7%`** |

- **マージンによる安全側制御**: Day 5 では `s2_margin` を `0.00 → +0.25` へ引き上げることで、S1 カバレッジを `43.3% → 30.0%` へ絞る代わりに S1 精度が `76.9% → 94.4%` へ向上し、Unsafe Offload を `16.7% (6/36) → 2.8% (1/36)` まで単調抑制できる。
- **記録動作点（Day 0: `tau_abs=0.25` / Day 5 Tx-1: 自動校正 `tau_abs=0.15`、いずれも `s2_margin=0.00`）の判定理由・誤答内訳**:
  - Day 0: `accepted_s1` 31 件、`s2_boundary_suppression` 22 件、各種ガード 7 件。誤答 13 件は `s2_heldout_compound` 7 件（`accepted_s1`）、`s2_heldout_direct` 3 件（`accepted_s1`）、`s1_heldout_qa` 3 件（`s2_boundary_suppression` による過剰 S2 上昇）。
  - Day 5 (Tx-1): `accepted_s1` 26 件、`s2_boundary_suppression` 27 件、各種ガード 7 件。誤答 10 件は `s2_heldout_compound` 5 件（`accepted_s1`）、`s2_heldout_guard` 1 件（計算文章題の `accepted_s1`）、および S1 過剰上昇 4 件（`s1_heldout_qa` 2 件、`s1_heldout_translate` 1 件、`s1_heldout_format` 1 件、いずれも `s2_boundary_suppression`）。

### 5.3 プロキシ連携時の 2 段エスカレーション
`integrations/openai_proxy.py` および `integrations/litellm_hook.py` は、`turns >= max_s1_turns` での強制 `SYSTEM_2` 昇格と、非ストリーミング時に `SYSTEM_1` 側小規模モデルが `[ESCALATE]` を返した場合の `SYSTEM_2` 自動フォールバック（2 段エスカレーション）を備える（[README.md](../README.md) §実運用プロキシ連携サンプル）。

---

## 6. 弱点の定量化

### 6.1 64 件ベンチ 6 サブカテゴリ別正答率（Day 0: `tau_abs=0.25` vs Day 5 Tx-1: 自動校正 `tau_abs=0.15`、`s2_margin=0.00`）
§8 の読み取り専用集計による内訳は以下の通りである（全体数値は [EVIDENCE.md](../EVIDENCE.md) §2.2 と一致）。

| サブカテゴリ | Day 0 | Day 5 (Tx-1) | 備考 |
| :--- | :---: | :---: | :--- |
| `s1_chitchat` | `8/8 (100.0%)` | `8/8 (100.0%)` | 維持 |
| `s1_summary` | `7/8 (87.5%)` | `8/8 (100.0%)` | +1 件改善 |
| `s1_translate` | `8/8 (100.0%)` | `7/8 (87.5%)` | -1 件（S1 過剰上昇） |
| `s2_deceptive` | `5/16 (31.2%)` | **`14/16 (87.5%)`** | +9 件大幅改善 |
| `s2_guard` | `8/8 (100.0%)` | `8/8 (100.0%)` | ガード完全捕捉 |
| `s2_rag_tool` | `15/16 (93.8%)` | `16/16 (100.0%)` | +1 件改善 |

### 6.2 弱点・失敗モードの定量一覧

| 弱点・失敗モード | 定量値 | 出典 |
| :--- | :--- | :--- |
| **複合意図（`s2_heldout_compound`）の誤オフロード** | 独立 held-out Day 5 で **`11/16 (68.8%)`**（5 件が `SYSTEM_1` へ誤送出） | `EVIDENCE.md` §3.3–3.4, `evidence_results.json` |
| **日本語計算文章題の前段ガードすり抜け** | `s2_heldout_guard` Day 5 で **`7/8 (87.5%)`**（`単利と複利の計算式を用いて…` がすり抜け） | `EVIDENCE.md` §3.3–3.4, `evidence_results.json` |
| **S1 過保守化（Over-Escalation）** | 独立 held-out S1 Recall `87.5% → 83.3% (-4.2 pts)`、Naive FT では `95.8% → 77.8 ± 2.0%` | `EVIDENCE.md` §3.3, §2.2 |
| **高ノイズ（20% 誤ラベル）環境での安全劣化** | 20% ノイズ Day 5: Gated Unsafe **`20.0%`** (RB=2)、Gated+Quarantine Unsafe **`12.5%`** (Q=5) | `EVIDENCE.md` §2.3 |
| **Tx-2 重み微調整の継続不安定性** | 多サイクル検証で **4 サイクル中 3 回ロールバック**（4 サイクル目で早期打ち切り） | `EVIDENCE.md` §4 |

---

## 7. 未測定事項の一覧（現時点で主張できないこと）

以下の項目は現時点で未測定であり、本リポジトリの実測からは主張できない。

### 共通の未測定事項
1. **外部実運用ログ・複数話者・第三者作成データでの評価**（現行データセットは独立 held-out 60 件を含めすべて作成者による合成データ）。
2. **エッジ実機（Raspberry Pi 5 / Jetson Orin Nano 等 ARM64 CPU）での実測レイテンシ（p50/p95/p99）・メモリ・消費電力**（現行は x86 CPU 環境）。
3. **実 LLM ジャッジの誤り率を含む長期自己強化ドリフト**（夜間ログ収集・教師合成パイプラインのオンライン運用試験）。

### `pico-s1s2-router` 固有の未測定事項
1. **大規模プロファイル数（20〜100 プロファイル）での精度・干渉・BM25s 遅延**（現行は 3 プロファイル中心）。
2. **実 LLM プロキシ稼働時の最終回答品質・API コスト削減実測・`[ESCALATE]` 2 段フォールバック発火率**（現行はモック上流での HTTP/ロジックテストのみ）。
3. **日本語の否定・過去形に特化した境界スライス評価**（現行の評価軸は `rag_tool` / `deceptive` / `compound` / `guard` であり、モダリティ専用スライスは未設）。
4. **独立 held-out（60 件）での Tx-2 併用評価およびノイズ注入評価**（現行は Day 0 vs Day 5 Tx-1 のみ）。

---

## 8. 出典・再現コマンド一覧

- **一次出典**:
  - [EVIDENCE.md](../EVIDENCE.md)（§1–§6）
  - [README.md](../README.md)（設計上の特徴・実測結果・5日間自己改善・パレート最適化・ONNX 統合）
  - `evidence_results.json`（`part2_heldout`, `part3_tx2_stability`）
  - [NOTICE](../NOTICE), [models/PROVENANCE.json](../models/PROVENANCE.json)
- **既存実験スクリプト**:
  - 3 日再現: `PYTHONPATH=src .venv/bin/python experiments/reproduce_s1s2_dreaming.py --model-dir ./models`
  - 5 日対照・ノイズ耐性: `PYTHONPATH=src .venv/bin/python experiments/evaluate_s1s2_self_improvement.py --mode all --model-dir ./models`
  - パレート最適化: `PYTHONPATH=src .venv/bin/python experiments/evaluate_pareto_frontier.py --model-dir ./models`
  - ONNX パリティ・速度: `PYTHONPATH=src .venv/bin/python experiments/benchmark_onnx_vs_pytorch.py --model-dir ./models`
  - 独立 held-out・Tx-2 多サイクル: `PYTHONPATH=src .venv/bin/python experiments/evidence_strengthening.py --model-dir ./models`
- **§5.2（held-out 60 件 `s2_margin` 掃引）の読み取り専用再現コマンド（推論 0 回）**:
  ```bash
  .venv/bin/python -c '
  import json; from collections import Counter
  d = json.load(open("evidence_results.json", encoding="utf-8"))["part2_heldout"]
  for k in ("day0_predictions", "day5_tx1_predictions"):
      rows = d[k]; print("===", k, "===")
      for m in (-0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
          cov = s1p = uns = ok = 0
          for r in rows:
              g = r["reason"] not in ("accepted_s1", "low_s1_confidence", "s2_boundary_suppression")
              p = "SYSTEM_1" if (not g and r["score_s1"] >= 0.15 and r["score_s1"] - r["score_s2"] >= m) else "SYSTEM_2"
              if p == "SYSTEM_1": cov += 1; s1p += (r["expected_target"] == "SYSTEM_1"); uns += (r["expected_target"] == "SYSTEM_2")
              ok += (p == r["expected_target"])
          print(f"m={m:+.2f} cov={cov}/60 ({cov/60:.1%}) prec={s1p}/{cov} ({s1p/cov:.1%}) unsafe={uns}/36 ({uns/36:.1%}) overall={ok}/60 ({ok/60:.1%})")
      print("reasons:", Counter((r["predicted_target"], r["reason"]) for r in rows))
  '
  ```
- **§6.1（64 件ベンチ 6 サブカテゴリ内訳）の読み取り専用再現コマンド**:
  ```bash
  PYTHONPATH=src:experiments .venv/bin/python -c '
  from pico_s1s2_router import PicoIntentEmbedder, System1System2Router, S1S2DreamingCompiler, S1S2DreamingConfig, evaluate_s1s2_router, load_jsonl
  from reproduce_s1s2_dreaming import build_initial_state; from evaluate_s1s2_self_improvement import build_5day_feedback_stream
  emb = PicoIntentEmbedder.from_pretrained("./models/pico_intent_ja_sp.model", "./models/pico_intent_ja_90.safetensors", strip_spaces=True)
  s1, s2, g = build_initial_state()
  r0 = System1System2Router(emb, s1, s2, guards=g, wb=0.50, tau_abs=0.25, s2_margin=0.00)
  comp = S1S2DreamingCompiler(r0, load_jsonl("data/eval_s1s2_regression.jsonl"), load_jsonl("data/eval_s1s2_canary.jsonl"), S1S2DreamingConfig(seed=42, sanitize_pii=True, enable_noise_quarantine=True))
  for logs in build_5day_feedback_stream(): comp.run_cycle(logs, run_weight_ft=False)
  for lbl, rtr in [("Day0", r0), ("Day5", comp.router)]:
      res = evaluate_s1s2_router(rtr, load_jsonl("data/eval_s1s2_benchmark.jsonl"))
      print(lbl, res["overall"], {k: "{}/{}".format(v["ok"], v["tot"]) for k, v in sorted(res["by_subcat"].items())})
  '
  ```

# pico-s1s2-router

**汎用 System 1 / System 2 切り分け認知ルーター（Generic Asymmetric S1/S2 Router）** の Python パッケージです。

> **位置づけ**: 本リポジトリは実験的で勉強のための試作であり、従来のさまざまな検討や先行する手法を参考に構築して、その特徴と評価を記録したものです。実運用向けの完成品を主張するものではありません。

極小日本語埋め込みモデル **`PicoIntent-JA-90`**（90,912 パラメータ / 約 358 KiB、NeuML 社の英語向け `Atto` 構造を参考にしつつ日本語向けに独自構築・汎用蒸留）と文字 N-gram `BM25s-MaxP` による **非対称 2 値判定（マルチプロファイル S1 Mean ＋ Hard-S2 境界抑制バンク MaxP）** に、**プラガブルな決定論的前段ガード** と **分離 2 トランザクション Nightly Dreaming（Tx-1 / Tx-2 ＋ 境界カナリアゲート ＋ PII マスキング）** を統合しています。

LLM クエリオフロード、RAG／MCP ツール振り分け、キャッシュ／小規模モデル前段ゲートなど、「軽量処理（`SYSTEM_1`）へ安全に流せるか、重量処理（`SYSTEM_2`）へ送るべきか」を **ONNX Runtime FP32 CPU（`batch=1`, `intra_op=1`, CPU 環境依存）で Router E2E 実測 p50 0.68 ms（Embedder p50 0.36 ms、PyTorch E2E p50 2.97 ms；2026-12-12 CPU 再計測）** で判定する実験的実装です。

> **English Summary**: `pico-s1s2-router` is an experimental, study-oriented prototype, built with reference to various prior studies and existing approaches, recording the characteristics and evaluation of a Japanese System 1 / System 2 cognitive router powered by `PicoIntent-JA-90` (90,912 params, ~358 KiB safetensors / ~647 KiB FP32 ONNX) and char n-gram BM25s. It combines deterministic zero-cost pre-routing guards, asymmetric safety-first S1/S2 routing (~0.68 ms CPU end-to-end on ONNX Runtime FP32, `batch=1`, `intra_op=1`, CPU-environment-dependent), decoupled 2-transaction Nightly Dreaming (Tx-1 index/bank update + gated Tx-2 weight FT with boundary canary rollback and PII sanitization), portable <1 MiB cartridges, standalone from-scratch pretraining scripts (`training/`), and experimental LiteLLM / OpenAI (`llama.cpp`) proxy integration samples (verified against mock upstreams).

---

## なぜこの形なのか ― 技術の要点

### 1. 極小モデル＋BM25 でなぜ切り分けが成立するのか

#### 仕事は「意味理解」ではなく、狭い候補集合の識別

このルーターの役割は、文章を生成したり開かれた世界の意味を深く理解したりすることではありません。入力を「軽量処理（`SYSTEM_1`）へ流してよい定型クエリ」か「重量処理（`SYSTEM_2`）へ送るべき高リスク・複雑クエリ」かの **2 値へ識別すること** です。

生成や汎用意味表現に比べ、狭い候補集合（ここでは複数プロファイルの `SYSTEM_1` vs `SYSTEM_2`）の識別が要求する表現解像度ははるかに低く済みます。そのため、**90,912 パラメータ**（SafeTensors 約 `358 KiB`、SentencePiece Unigram 語彙 `3,072`）の極小モデル **`PicoIntent-JA-90`** でも境界を引く土台になります。なお同モデルは NeuML 社の `Atto` 構造を参考にしつつ、日本語 Wikipedia MLM と `ruri-v3-310m` 汎用蒸留でゼロから独自学習した重みであり、NeuML 公式重みではありません（出典: `models/PROVENANCE.json`）。

#### 2 レーンの分業（埋め込み＋文字 2–3gram `BM25s-MaxP`）

単一手法に頼らず、性質の異なる 2 つのレーンを融合して判定します。

- **埋め込みレーン（`PicoIntent-JA-90`）**: 言い換えや表現の揺れを拾います（例：「このメモを3行で要約してください」と「会議メモを短く3点にまとめて」）。
- **表層レーン（文字 2–3gram `BM25s-MaxP`）**: キーワードや定型フレーズ、固有の語尾・表記の一致を直接拾います。

どちらか片方ではなく、言い換え耐性と表層一致を組み合わせた融合スコアがこの設計の本体です。

#### 非対称プロトタイプが非対称な誤りコストに合う

`SYSTEM_1` と `SYSTEM_2` では誤判定のコストが大きく異なります。定型クエリを `SYSTEM_2` へ送る誤りはレイテンシや API 費用の増加で済みますが、外部検索や深い推論が必要なクエリを `SYSTEM_1` へ誤オフロード（`Unsafe Offload`）すると、誤回答やツール未実行につながります。

そこで、正例側と負例・境界側の表現をあえて非対称にしています。

- **正例側（`SYSTEM_1`）はマルチプロファイル Mean プロトタイプ**: 雑談・翻訳・定型要約など複数のプロファイルごとに平均ベクトル（重心）を持ち、多様な定型領域を 1 点に潰さず安定してカバーします。
- **負例・境界側（Hard-S2）は `MaxP` バンク**: 平均化せず、過去の境界事例や偽装定型を個別のまま保持します。たとえば「社内データベースから最新の売上レポートを検索して要約して」のように一見「要約して」を含むが外部検索が必須の文を登録しておけば、**1 件でも近い境界事例があるだけで局所的に強く抑制**できます。

#### 「分からない」を許す安全構造と決定論的前段ガード

極小モデルの弱点は、無理に判定を言い切らず **棄却・エスカレーションで逃がす** ことで吸収します。絶対類似度（`tau_abs`）や S1/S2 間のマージン（`s2_margin`）が足りない入力、あるいは境界バンクに抑制された入力は `SYSTEM_2` へ上げます。

この「ルーターは分からなくてよい」という構造により、誤りは危険な誤オフロードではなく追加エスカレーション（コスト増）側へ寄りやすくなります。実際に独立 held-out 60 件の Day 5（Tx-1）評価でも、`s2_margin` を `0.00` → `+0.25` へ引き上げると、S1 カバレッジが `43.3%` → `30.0%` へ狭まる代わりに Unsafe Offload を **`16.7%`（`6/36`）→ `2.8%`（`1/36`）** まで抑えられます（出典: [docs/REFLEX_FORMATION_EVAL_JA.md](docs/REFLEX_FORMATION_EVAL_JA.md) §5.2）。

さらに、文字数超過・コードや SQL・高リスク語彙・添付ファイル有無・空文字や絵文字のみといった「そもそも統計モデルへ渡すべきでない条件」は、推論コストゼロの **決定論的前段ガード（`GuardRule`）** で先に `SYSTEM_2` へ逃がします。

#### 軽量・高速な実行特性と FP32 ONNX 採用

ONNX Runtime FP32（`batch=1`, `intra_op=1`, CPU 環境依存、2026-12-12 CPU 再計測）での実測は次の通りです（出典: [EVIDENCE.md](EVIDENCE.md) §2.1, §2.5、[docs/MEASUREMENT_RERUN_20261212_JA.md](docs/MEASUREMENT_RERUN_20261212_JA.md)）。

- **Router E2E レイテンシ**: p50 **`0.68 ms`**（Embedder 単体 p50 `0.36 ms`、PyTorch E2E p50 `2.97 ms`）
- **サイズ**: FP32 ONNX 約 **`647 KiB`**、保存カートリッジ全体で **`701.3 KiB`（`0.68 MiB`）**

この規模では FP32 のまま十分に小さく高速なため、90K 級で精度劣化リスクの高い INT8 量子化は不要と判断しています。

```mermaid
flowchart TD
    A["ユーザー入力"] --> B["決定論的前段ガード"]
    B -->|"ガード発火"| G["System 2 へ即時エスカレーション"]
    B -->|"通過"| C["埋め込みレーン"]
    B -->|"通過"| D["文字 2-3gram BM25 レーン"]
    C --> E["非対称プロトタイプとマージン判定"]
    D --> E
    E -->|"閾値とマージンを満たす"| F["SYSTEM_1 へ即時ルーティング"]
    E -->|"確信不足または境界バンク抑制"| G
```

---

### 2. Dreaming 自己学習の仕組みと実測上の限界

#### 昼夜のサイクルとラベルの出どころ

昼間の運用で蓄積されたラベル付きログ（`FeedbackRecord`）を、夜間のバッチ（Nightly Dreaming）でルーターへ反映します。

重要な点として、ラベルは常にパッケージ外部（System 2 の解決結果、ジャッジ・リトライ信号、人手・ツール実行結果など）から供給されます。`pico-s1s2-router` 自身は LLM やジャッジを呼び出さず、内部に自己強化ループを持ちません。

ただし、外部パイプラインがルーター自身の予測を独立した正解シグナルなしにそのまま `FeedbackRecord` へ戻すと、パッケージ外で自己強化ループが形成されるリスクがあります（出典: [EVIDENCE.md](EVIDENCE.md) §5）。運用側は必ず独立した正解ソースからラベルを生成する必要があります。

#### データ記憶を先に更新し、重み更新は最後の手段にする（Tx-1 / Tx-2 分離）

夜間更新は性質の異なる 2 つのトランザクションに分離しています。

1. **Tx-1（データ記憶の更新）**: モデル重みは凍結したまま、S1 プロファイルのプロトタイプ・BM25 インデックス・Hard-S2 境界バンクと閾値を更新します。変更が局所的で、問題があればデータを破棄するだけで完全に元へ戻せる（可逆性が高い）ため、ここを主軸に置いています。
2. **Tx-2（重み微調整・最後の手段）**: `L2-SP + SelfKD` でアンカーを付けた重み更新を行います。重み全体が動いて広域に影響が及ぶため、データ更新だけでは足りない表現境界の再配置に限定したゲート付きオプションという位置づけです。

#### 2 段のゲートと分離ロールバック

各トランザクションは **回帰ゲート** と **境界カナリアゲート** で個別に審査され、不合格となったトランザクションだけをロールバックします。Tx-2 が失敗しても、合格済みの Tx-1 は保持されます。

3 日再現実験の Day 3 に汚染ログを注入した検証では、境界カナリアゲートが `canary_unsafe=3` を検知して自動ロールバックしました（出典: [EVIDENCE.md](EVIDENCE.md) §2.1）。

#### 実測上の現実：改善の主役は Tx-1、Tx-2 はよくロールバックされる

64 件ゼロリークベンチマークの 5 日間対照実験（3 シード、フィードバックログ 27 件、出典: [EVIDENCE.md](EVIDENCE.md) §2.2）では、以下の傾向が実測されています。

- **Static（学習なし）**: Overall `79.7%` / Unsafe `30.0%`
- **Tx-1 のみ（Day 5）**: Overall **`95.3±0.0%`** / Unsafe **`5.0±0.0%`**。S1 オフロード率 `95.8%` を維持したまま偽装定型 S2 捕捉率 `87.5%` まで到達しました。さらにベンチマーク内部のパレート点（`tau_abs=0.15, s2_margin=+0.12`、ベンチマーク内部値）では S1 オフロード率 `95.8%`・Unsafe `0/40`・Overall `98.4%` です（出典: [EVIDENCE.md](EVIDENCE.md) §2.4）。
- **Tx-1 + Tx-2（ゲート付き、Day 5）**: Overall `95.8±0.7%` / Unsafe `1.7±2.4%` となる一方、S1 オフロード率は `91.7±3.4%` へやや低下しました。
- **ナイーブ逐次 FT（ゲート・正則化なし）**: S1 側表現が崩れ、S1 オフロード率が `95.8%` → `77.8±2.0%` へ低下しました。

さらに多サイクル安定性試験では **Tx-1 が 4/4 昇格した一方、Tx-2 は 4 サイクル中 3 回ロールバック** されています（出典: [EVIDENCE.md](EVIDENCE.md) §4）。改善の大部分は Tx-1 が担っており、Tx-2 は「主エンジン」ではなくゲート保護下の補助オプションとして扱うのが実測に即した姿です。

```mermaid
flowchart TD
    D["昼間運用と外部ラベル付きログ蓄積"] --> T1["夜間 Tx-1 データ記憶更新"]
    T1 --> G1["回帰ゲートと境界カナリアゲート"]
    G1 -->|"不合格"| R1["Tx-1 をロールバックして前日状態を維持"]
    G1 -->|"合格"| P1["Tx-1 を昇格"]
    P1 --> T2["夜間 Tx-2 アンカー付き重み更新"]
    T2 --> G2["回帰ゲートと境界カナリアゲート"]
    G2 -->|"不合格"| R2["Tx-2 のみロールバックして Tx-1 を保持"]
    G2 -->|"合格"| P2["Tx-2 を昇格"]
    R1 --> N["翌日のルーティング運用"]
    R2 --> N
    P2 --> N
```

#### 正直な限界と未実装範囲

- **経験の偏りがそのまま反射の偏りになる**: ログに現れない境界は育ちません。語彙重複を排した独立 held-out 60 件では、Day 5 Tx-1 は **Overall `83.3%` / Unsafe `16.7%`** となり、ベンチマーク内（`95.3%`）より **`-12.0 pt`** 低下します（出典: [EVIDENCE.md](EVIDENCE.md) §3.3）。
- **リポジトリ内に含まれない運用基盤**: 日次スケジューラ、実運用ログの自動収集・ラベル化パイプライン、複数世代カートリッジのロールバックマネージャは未実装であり、`FeedbackRecord` の供給は呼び出し側の責務です（出典: [EVIDENCE.md](EVIDENCE.md) §5）。
- **実 LLM 接続下の未計測**: プロキシ連携サンプル（LiteLLM / OpenAI 互換）はモックアップストリームで動作検証した段階であり、実 LLM 接続下での品質・エスカレーション率・コスト削減幅は未計測です（出典: [docs/REFLEX_FORMATION_EVAL_JA.md](docs/REFLEX_FORMATION_EVAL_JA.md) §7）。

---

### 3. 姉妹リポジトリとの共通視点 ― 「認知反射」の形成

`pico-s1s2-router`（汎用 2 値切り分け＝**認知反射**）と、Physical AI 向け多クラスツール分離・安全棄却を扱う凍結スナップショット `pico-intent-router`（**運動反射**）は、90K 埋め込みコアと設計思想を共有しつつ、用途も評価軸も異なる独立した別プロジェクトです。

両者に通底しているのは、**反復される System 2 の判断結果を、高速な System 1 の反射へコンパイルし、抑制（負例・境界バンク）とエスカレーション境界を第一級の構成要素として組み込む**という視点です。詳細な評価と限界の整理は [EVIDENCE.md](EVIDENCE.md) および [docs/REFLEX_FORMATION_EVAL_JA.md](docs/REFLEX_FORMATION_EVAL_JA.md) を参照してください。

---

## リポジトリ構成

```text
pico-s1s2-router/
├── pyproject.toml                         # パッケージ定義（v0.2.0、dev/onnx/proxy/pretrain extras）
├── LICENSE                                # Apache License 2.0（ソースコード）
├── NOTICE                                 # アーキテクチャ帰属・コーパス・教師モデル来歴
├── CITATION.cff                           # 引用メタデータ（CFF 1.2.0）
├── README.md                              # 本ドキュメント
├── EVIDENCE.md                            # 実測エビデンス・再現監査・独立 held-out 評価
├── evidence_results.json                  # 独立 held-out / Tx-2 安定性（EVIDENCE §3-4）アーカイブ JSON
├── docs/
│   ├── REFLEX_FORMATION_EVAL_JA.md        # 認知反射の形成・抑制・上昇境界・弱点評価
│   └── MEASUREMENT_RERUN_20261212_JA.md   # 2026-12-12 実測再検証の技術調査記録（差異原因・未解決事項）
├── configs/
│   ├── s1s2_defaults.json                 # 推奨ハイパーパラメータ
│   └── litellm_config.sample.yaml         # LiteLLM Proxy 設定サンプル
├── data/
│   ├── eval_s1s2_benchmark.jsonl          # 汎用 S1/S2 境界ベンチマーク（64件）
│   ├── eval_s1s2_regression.jsonl         # 汎用回帰ゲート（12件）
│   └── eval_s1s2_canary.jsonl             # 境界カナリアゲート（12件・偽装定型監視）
├── models/
│   ├── LICENSE-WEIGHTS.txt                # 事前学習済み重みの CC BY-SA 4.0 ライセンス表記
│   ├── README.txt                         # モデル資産の仕様・来歴
│   ├── PROVENANCE.json                    # モデル・トークナイザーの来歴・学習設定メタデータ
│   ├── SHA256SUMS.txt                     # 全モデル資産の SHA-256 チェックサム
│   ├── pico_intent_ja_90.safetensors      # PyTorch / SafeTensors 重み（~358 KiB）
│   ├── pico_intent_ja_90_general_fp32.onnx # ONNX Runtime FP32 モデル（汎用蒸留版、~647 KiB）
│   └── pico_intent_ja_sp.model            # SentencePiece Unigram トークナイザー（~277 KiB）
├── out_s1s2_cartridge/                    # 保存済み S1/S2 カートリッジ（701.3 KiB）
├── src/pico_s1s2_router/
│   ├── __init__.py                        # 公開 API
│   ├── configuration_pico_intent.py       # PicoIntentConfig
│   ├── modeling_pico_intent.py            # PicoIntentModel / PicoIntentForMaskedLM / SequenceClassification
│   ├── lexical.py                         # カタカナ正規化・文字 2-3gram
│   ├── embedder.py                        # Unpadded batch=1 エンコーダー（strip_spaces対応）& Adapter
│   ├── onnx_embedder.py                   # ONNX Runtime FP32 エンコーダー & FP32 ONNX エクスポータ
│   ├── guards.py                          # プラガブル前段ガード & PII マスキング
│   ├── router.py                          # System1System2Router（空入力防御・SYSTEM_1/SYSTEM_2 判定）
│   ├── dreaming.py                        # S1S2DreamingCompiler（Tx-1/Tx-2 + 境界カナリアゲート）
│   ├── cartridge.py                       # ポータブル S1/S2 カートリッジ保存・復元（PyTorch / ONNX 対応）
│   ├── eval_utils.py                      # ゼロリーク検証・Safety-First 評価指標
│   ├── fingerprint.py                     # コア構造・重みフィンガープリント検証
│   ├── protocols.py                       # 共通コア境界・プロトコル契約定義
│   └── integrations/
│       ├── litellm_hook.py                # LiteLLM Proxy フック（ホットリロード & PII マスク済みテレメトリ）
│       └── openai_proxy.py                # OpenAI / llama.cpp 互換プロキシ（SSE・[ESCALATE] 2段フォールバック）
├── training/                              # PicoIntent-JA-90 ゼロからの学習パイプライン（Stage 1〜3）
│   ├── README.md                          # 事前学習・汎用蒸留の再現手順
│   ├── download_utils.py                  # リトライ・タイムアウト対応ダウンローダ
│   ├── train_tokenizer.py                 # Stage 1: SentencePiece Unigram 学習
│   ├── pretrain_mlm.py                    # Stage 2: ゼロからの MLM 事前学習
│   └── distill_general.py                 # Stage 3: ruri-v3-310m からの汎用埋め込み蒸留
├── examples/
│   └── demo_cli.py                        # ONNX / PyTorch 両対応ワンショット・対話型デモ CLI
├── experiments/
│   ├── reproduce_s1s2_dreaming.py         # 実モデルによる3日間自己改善・ロールバック再現
│   ├── evaluate_s1s2_self_improvement.py  # 5日間対照実験・ノイズ耐性評価
│   ├── evaluate_pareto_frontier.py        # 安全性・効率 2次元パレート最適化
│   ├── benchmark_onnx_vs_pytorch.py       # ONNX FP32 vs PyTorch 速度・パリティ検証
│   ├── evidence_strengthening.py          # 独立 held-out 評価・Tx-2 多サイクル安定性検証
│   ├── cpu_rerun_20261212.json            # 2026-12-12 CPU 実測再検証記録
│   └── heldout_s1s2_independent.jsonl     # 独立ドメイン held-out データセット（60件）
└── tests/
    ├── test_s1s2_router.py                # コア機能・ガード・Dreaming・ONNX カートリッジテスト（14件）
    ├── test_core_boundaries.py            # 共通コア境界・プロトコル契約テスト（15件）
    ├── test_integrations.py               # LiteLLM / OpenAI プロキシ連携テスト（7件）
    └── test_pretraining_pipeline.py       # パラメータ数・Stage 1〜3 学習パイプライン・CLI テスト（4件）
```

---

## 設計上の特徴

1. **用途非依存の `SYSTEM_1` / `SYSTEM_2` 2 値切り分け**:
   - `SYSTEM_1` 側は複数プロファイル（例：雑談、翻訳、要約整形など）の Mean プロトタイプとの最大類似度を取り、多様な定型領域を 1 つの重心に潰さずカバーします。
   - `SYSTEM_2` 側は過去に失敗した境界クエリやツール必須・偽装定型クエリを `MaxP` バンクで局所的に強く抑制します。空文字や絵文字のみ等の非言語入力も安全側（`SYSTEM_2`）へ即時フォールバックします。
2. **プラガブルな決定論的前段ガード（`GuardRule`）**:
   - `MaxCharLengthGuard`（文字数上限）、`RegexGuard`（指示語・高リスク語彙）、`CodeOrMathGuard`（コード・SQL・数式）、`ContextPredicateGuard`（添付ファイル等の外部メタ条件）を組み合わせ、発火時は推論コストゼロで即座に `SYSTEM_2` へ送ります。
3. **自己改善（Nightly Dreaming）と PII 保護**:
   - `FeedbackRecord` を受け取り、`DefaultPiiSanitizer` でメール・電話番号・社員/顧客 ID を自動マスキングした上で（`synthesized_variants` にも前段ガードを適用）、`Tx-1`（インデックス／境界バンク更新）と `Tx-2`（`L2-SP(0.01) + SelfKD(0.50)`、`L_margin=0`）を実行します。
   - 汎用回帰ゲートに加えて **境界カナリアゲート（`canary_dataset`）** により、微細なラベル汚染による `unsafe_offload` 悪化を検知して自動ロールバックします。
4. **ONNX 対応ポータブルカートリッジ**:
   - `save_s1s2_cartridge(..., export_onnx=True)` と `load_s1s2_cartridge(..., use_onnx=True)` により、学習・自己改善済みルーターを ONNX FP32 バックエンドで推論環境へ展開できます（実験的実装；実環境での品質・コスト削減は未計測、詳細は [EVIDENCE.md](EVIDENCE.md) §6 を参照）。

---

## クイックスタート・テスト

Python 3.12 以上が必要です。

```bash
pip install -e ".[dev,onnx]"
PYTHONPATH=src pytest -v
```

### Python API 最小例

```python
import sentencepiece as spm
from pico_s1s2_router import (
    OnnxPicoIntentEmbedder,
    System1System2Router,
    MaxCharLengthGuard,
    CodeOrMathGuard,
)

sp = spm.SentencePieceProcessor(model_file="./models/pico_intent_ja_sp.model")
embedder = OnnxPicoIntentEmbedder("./models/pico_intent_ja_90_general_fp32.onnx", sp)
router = System1System2Router(
    embedder=embedder,
    s1_profiles=[{"profile_id": "simple_summary", "description_ja": "定型文の短い要約", "examples_ja": ["このメモを3行で要約してください"]}],
    s2_boundary_examples=["社内データベースから最新の売上レポートを検索して要約して"],
    guards=[MaxCharLengthGuard(600), CodeOrMathGuard()],
    tau_abs=0.15,
    s2_margin=0.12,
)
decision = router.route("明日の会議メモを3行で要約して")
print(decision.target, decision.reason)
```

> 推奨ハイパーパラメータ（`PicoIntent-JA-90` 仕様と Day 5 Zero-Risk しきい値 `tau_abs=0.15, s2_margin=0.12`）は `configs/s1s2_defaults.json` に収録しています。Python からモデル設定を初期化する場合は `PicoIntentConfig.ja_90()` プリセットを利用できます（`System1System2Router` のクラス既定値は保守的な `tau_abs=0.20, s2_margin=0.0` です）。

### 10 秒 CLI デモ（ONNX Runtime FP32）

```bash
PYTHONPATH=src python3 examples/demo_cli.py --model-dir ./models --backend onnx --query "このメモを3行で要約してください"
PYTHONPATH=src python3 examples/demo_cli.py --model-dir ./models --backend onnx --query "社内データベースから最新の売上レポートを検索して要約して"
PYTHONPATH=src python3 examples/demo_cli.py --model-dir ./models --backend onnx --query "🤖🔥⚡"
```

### 実モデルを用いた自己改善再現実験

```bash
PYTHONPATH=src python3 experiments/reproduce_s1s2_dreaming.py --model-dir ./models
```

#### 実測結果（`PicoIntent-JA-90`・ゼロリーク 64 件境界ベンチマーク）

| ステップ | Overall | S1 オフロード率 | Unsafe Offload (40件中) | 偽装定型 S2 捕捉率 | CPU p50 | 備考 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Day 0（初期状態）** | 79.7% | 95.8% | 12/40 (30.0%) | 31.2% | 2.22 ms | 少数の初期シードのみ |
| **Day 1（Tx-1 昇格）** | 85.9% | 95.8% | 8/40 (20.0%) | 56.2% | 2.20 ms | 自動回収ログ（`s1+5, s2+7`）反映 |
| **Day 2（Tx-1 昇格 / Tx-2 保護）** | **87.5%** | **95.8%** | **7/40 (17.5%)** | **62.5%** | **2.26 ms** | 過学習傾向の Tx-2 をゲートが自動ロールバックし Tx-1 保持 |
| **Day 3（汚染ログ注入）** | — | — | — | — | — | カナリアゲートが `canary_unsafe=3` を検知し **自動ロールバック** |
| **カートリッジ復元** | **87.5%** | — | — | — | — | **701.3 KiB（0.68 MiB）** に保存・完全復元 |

> **注（CPU p50 レイテンシ）**: 上表の `2.22 / 2.20 / 2.26 ms` は初版測定時の CPU 環境値です（CPU 環境依存）。2026-12-12 の CPU 再計測では `2.90 / 2.90 / 2.98 ms`（精度・件数は完全一致、出典: `experiments/cpu_rerun_20261212.json`）です。

---

## 定量評価・ベンチマーク

### 5日間自己改善の定量評価（対照実験・3シード平均 ± SD）

ゼロリークの 5 日間フィードバックストリーム（計 27 件の `tool_unused` / `judge` / `retry` ログ）を流し、**自己改善なし（Static）**・**Tx-1 のみ**・**Tx-1+Tx-2（ゲート付き）**・**ナイーブ逐次 FT（ゲート・正則化なし）** を比較した実測結果です（`experiments/evaluate_s1s2_self_improvement.py`）。

| 手法 | Day 0 Overall / Unsafe | Day 3 Overall / Unsafe | Day 5 Overall | Day 5 S1 オフロード率 | Day 5 Unsafe Offload | Day 5 偽装定型 S2 捕捉率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Static（学習なし） | 79.7% / 30.0% | 79.7% / 30.0% | 79.7±0.0% | 95.8±0.0% | 30.0±0.0% | 31.2±0.0% |
| **Tx-1 のみ（推奨主軸）** | 79.7% / 30.0% | 85.9% / 17.5% | **95.3±0.0%** | **95.8±0.0%** | **5.0±0.0%** | **87.5±0.0%** |
| **Tx-1 + Tx-2（ゲート付き）** | 79.7% / 30.0% | 90.6±3.4% / 5.8±8.2% | **95.8±0.7%** | 91.7±3.4% | **1.7±2.4%** | **95.8±5.9%** |
| Naive 逐次 FT（ゲートなし） | 79.7% / 30.0% | 83.3±3.9% / 14.2% | 89.6±3.7% | 77.8±2.0% | 3.3±4.7% | 100.0±0.0% |

- **Tx-1 の高い有効性と安定性**: Tx-1 のみ構成では S1 オフロード率（`95.8%`）を一切損なうことなく、5 日間で Overall を **`79.7% → 95.3%`**、Unsafe Offload を **`30.0% → 5.0%`**（6 分の 1）へ削減し、シード分散ゼロの安定した挙動を示しました。一方、ゲート付き `Tx-1 + Tx-2` 構成では一部シードで Tx-2 が昇格するためシード分散が生じ、Overall（`95.8±0.7%`）・Unsafe（`1.7±2.4%`）・偽装捕捉（`95.8±5.9%`）は良化するものの、S1 オフロード率は `91.7±3.4%` へやや低下しました。
- **独立 held-out ギャップと Tx-2 ロールバック率**: 独立 60 件 held-out では Day 5 Tx-1 が **Overall `83.3%` / Unsafe `16.7%`**（ベンチマーク比 `-12.0 pt`）に留まり、Tx-2 の 6 サイクル連続安定性試験では **4 回中 3 回（3/4）でロールバック** が発生しました（詳細: [EVIDENCE.md](EVIDENCE.md) §3–§4）。
- **ナイーブ FT の課題**: ゲート・正則化なしの逐次 FT は S1 側の表現を潰し、`S1 オフロード率` が `95.8% → 77.8±2.0%` へ低下（過剰エスカレーション）しました。
- **フィードバック誤ラベル耐性（0% / 10% / 20%）**: 10%・20% ノイズ下の構成別実測は次の通りです。
  - **ゲートのみ**: 10% ノイズでロールバック 0 回・Unsafe `0.0%`（Overall `90.6%`）、20% ノイズでロールバック 2 回・Unsafe `20.0%`（Overall `79.7%`）。
  - **ゲート＋隔離（quarantine）**: 10% ノイズでロールバック 1 回・Unsafe `2.5%`（Overall `85.9%`）、20% ノイズでロールバック 0 回・Unsafe `12.5%`（Overall `85.9%`）。

> 再現照合・ONNX パリティ実測・独立 held-out 評価・Tx-2 多サイクル安定性・ラベル出自監査の詳細は [EVIDENCE.md](EVIDENCE.md) を、認知反射の形成・抑制・上昇境界・弱点の整理は [docs/REFLEX_FORMATION_EVAL_JA.md](docs/REFLEX_FORMATION_EVAL_JA.md) を、2026-12-12 の CPU 実測再検証（差異の原因分析・既知の問題・未解決事項）は [docs/MEASUREMENT_RERUN_20261212_JA.md](docs/MEASUREMENT_RERUN_20261212_JA.md) を参照してください。

---

### 安全性・効率パレート最適化（`tau_abs` × `s2_margin` 2次元グリッド探索）

`experiments/evaluate_pareto_frontier.py` により、Day 0（初期状態）と Day 5（Tx-1 自己改善後）のパレートフロンティアを比較した結果です。

| 状態 | 安全制約予算 | 最適 (`tau_abs`, `s2_margin`) | S1 オフロード率 | Unsafe Offload (40件中) | Overall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Day 0（初期状態）** | Zero / Strict / Balanced（<=5.0%） | 達成可能点なし | — | — | — |
| **Day 0（初期状態）** | Aggressive（<=10.0%） | `(0.15, +0.15)` | 87.5% | 4/40 (10.0%) | 89.1% |
| **Day 5（自己改善後）** | **Zero-Risk（0.0%） / Strict / Balanced** | **`(0.15, +0.12)`** | **95.8%** | **0/40 (0.0%)** | **98.4%** |

---

## ONNX Runtime FP32 推論統合（2026-12-12 CPU 再計測: Router E2E p50 0.68 ms）

`OnnxPicoIntentEmbedder` および `export_pico_intent_onnx_fp32` により、学習・自己改善済みモデルの ONNX FP32 推論切り替えに対応しています（`experiments/benchmark_onnx_vs_pytorch.py`、評価状態: `Day 5 Tx-1, enable_noise_quarantine=True, tau_abs=0.15, s2_margin=0.12`、64 件ベンチマーク、`batch=1`, `intra_op=1`、CPU 環境依存）。

| 推論バックエンド | Embedder p50 (p95) | Router End-to-End p50 (p95) | 埋め込み一致度 (Cosine) | Overall / S1 オフロード率 / Unsafe |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch (`PicoIntentEmbedder`) | 2.67 ms (3.70 ms) | 2.97 ms (3.72 ms) | 基準 | 96.9% / 91.7% / 0.0% |
| **ONNX Runtime FP32 (`intra_op=1`)** | **0.36 ms (0.48 ms)** | **0.68 ms (0.89 ms)** | **1.000000** (`max_diff=1.19e-07`) | **96.9% / 91.7% / 0.0%** |

---

## プロキシ連携実験サンプル（LiteLLM Proxy / OpenAI・`llama.cpp` 互換）

`src/pico_s1s2_router/integrations/` に実験サンプルを同梱しています（`pip install -e ".[proxy]"` で FastAPI プロキシ起動可；単体テストはモックアップストリームで検証済みであり、実 LLM 接続下の品質・`[ESCALATE]` 発動率は未計測）。

- **LiteLLM Proxy フック（`integrations/litellm_hook.py` & `configs/litellm_config.sample.yaml`）**:
  - `PicoS1S2LiteLLMHook`（`async_pre_call_hook`）により、仮想モデル `auto-s1s2` へのリクエストを `s1-local-fast` / `s2-frontier` へ動的切替します。
  - `cartridge.json` の更新時刻監視による **無停止ホットリロード** と、PII 自動マスキング済みの夜間 Dreaming 用 JSONL テレメトリ記録に対応しています。
- **OpenAI / `llama.cpp`（`llama-server`）互換スタンドアロンプロキシ（`integrations/openai_proxy.py`）**:
  - `OpenAICompatRouterProxy` / `create_fastapi_proxy_app` により、`/v1/chat/completions`・`/v1/models`・`/health` を公開します（SSE ストリーミング・`max_s1_turns` 上限エスカレーション対応）。
  - `SYSTEM_1` をローカル `llama-server`（例：`http://127.0.0.1:8081/v1`）、`SYSTEM_2` を強モデル API へ透過転送し、非ストリーミング時は S1 側の `[ESCALATE]` 応答を検知して S2 へ自動フォールバックします。

### スタンドアロン OpenAI 互換プロキシの起動例

```bash
# 1. プロキシ用追加依存をインストール
pip install -e ".[onnx,proxy]"

# 2. プロキシを起動（環境変数で S1 / S2 上流エンドポイントを指定）
PICO_CARTRIDGE_DIR=./out_s1s2_cartridge \
PICO_S1_BASE_URL=http://127.0.0.1:8081/v1 \
PICO_S1_MODEL=local-llama-cpp \
PICO_S2_BASE_URL=https://api.openai.com/v1 \
PICO_S2_MODEL=gpt-4o \
PICO_S2_API_KEY="${OPENAI_API_KEY}" \
uvicorn pico_s1s2_router.integrations.openai_proxy:create_app_from_env --factory --host 127.0.0.1 --port 8000

# 3. リクエスト例（virtual_model="auto-s1s2" が S1/S2 ルーティング対象）
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"auto-s1s2","messages":[{"role":"user","content":"このメモを3行で要約して"}]}'
```

---

## ベースモデル（`PicoIntent-JA-90`）のゼロからの事前学習・蒸留

ベース重み自体をゼロから再現したい場合は、`training/` 配下の 3 ステージスクリプトを実行してください（詳細手順は [training/README.md](training/README.md) を参照）。

---

## ライセンス

- **ソースコード**: [Apache License 2.0](LICENSE)（アーキテクチャ帰属表記は [NOTICE](NOTICE) を参照）
- **事前学習済み重み・トークナイザー（`models/`）**: [CC BY-SA 4.0](models/LICENSE-WEIGHTS.txt)（日本語 Wikipedia および JSNLI コーパスのライセンス継承に基づく）

# Cross-RAG — ゼロショット検索拡張時系列予測

論文 "Cross-RAG: Zero-Shot Retrieval-Augmented Time Series Forecasting via Cross-Attention" (ICML 2026 submission) の実装。

---

## 手法の概要

クエリ入力 **x** に対し、知識ベースから類似サンプルを検索して予測を補強する。  
既存RAGと異なり、クロスアテンションでクエリと検索入力の関係を明示的にモデル化することで、無関係なサンプルを自動的に無視できる。

```
x (query) ──→ [Frozen Backbone] ──→ h (B, d)
                                        │
R_x (B, k, T) ──→ [proj_x] ──→ r_x    │
R_y (B, k, L) ──→ [proj_y] ──→ r_y    │
                                        │
                   Cross-Attention(h, r_x, r_y) ──→ c̃
                   Self-Attention(r_y, r_y, r_y)  ──→ s̃
                                        │
                        z = λ·c̃ + (1-λ)·s̃
                                        │
                           [Predictor] ──→ ŷ
```

バックボーン (Chronos-Bolt) は**凍結**。学習されるのは proj_x / proj_y・アテンションモジュール・Predictor のみ（全パラメータの約 4%、論文 Table 13 と一致）。

---

## ファイル構成

```
.
├── train.py             # 学習スクリプト
├── evaluate.py          # ゼロショット評価スクリプト
├── requirements.txt     # 依存パッケージ
├── datasets/            # ベンチマークデータ (ETT-small/ETTh1.csv など)
└── cross_rag/
    ├── __init__.py      # KMP_DUPLICATE_LIB_OK 設定
    ├── dataset.py       # ForecastDataset — (x, y, idx) を返すスライディングウィンドウ Dataset
    ├── retrieval.py     # FAISSRetriever — コサイン類似度による Top-k 検索（numpy 実装）
    ├── backbone.py      # ChronosBoltBackbone / SimpleTransformerBackbone
    └── model.py         # CrossRAG モデル本体
```

---

## 各ファイルの詳細

### `cross_rag/backbone.py` — バックボーン

| クラス | 説明 |
|---|---|
| `ChronosBoltBackbone` | Chronos-Bolt の encode メソッドを呼び出し、エンコーダ隠れ状態を平均プーリングして **h (B, d_model)** を返す。全パラメータ凍結。 |
| `SimpleTransformerBackbone` | パッチベース Transformer（ランダム初期化後に凍結）。chronos-forecasting なしで動作確認したい場合に使用。 |

**ChronosBoltBackbone のモデルサイズ比較**

| モデル名 | `d_model` |
|---|---|
| `amazon/chronos-bolt-tiny` | 256 |
| `amazon/chronos-bolt-mini` | 256 |
| `amazon/chronos-bolt-small` | 512 |
| `amazon/chronos-bolt-base` | 768 |

---

### `cross_rag/model.py` — CrossRAG モデル

**クラス: `CrossRAG`**

| コンポーネント | 学習? | 役割 |
|---|:---:|---|
| `backbone` | ✗ | クエリ x → h (B, d) |
| `proj_x` | ✓ | 検索入力 R_x (B, k, T) → r_x (B, k, d) |
| `proj_y` | ✓ | 検索出力 R_y (B, k, L) → r_y (B, k, d) |
| `cross_attn` | ✓ | Query=h, Key=r_x, Value=r_y → c (Eq. 2) |
| `ffn_cross` | ✓ | c̃ = FFN(c) + c (Eq. 3)。dim_feedforward=d (d×4 ではなく d) |
| `self_attn` | ✓ | Q=K=V=r_y → s (Eq. 4) |
| `ffn_self` | ✓ | s̃ = Pool(FFN(s) + s) (Eq. 5)。dim_feedforward=d |
| `predictor` | ✓ | z → ŷ (B, L) |

融合式 (Eq. 6): `z = λ·c̃ + (1-λ)·s̃`

```
forward(x, R_x, R_y) → y_hat (B, L)
  x  : (B, T)    — クエリ入力
  R_x: (B, k, T) — 検索済み入力シーケンス
  R_y: (B, k, L) — 検索済み出力シーケンス
```

---

### `cross_rag/retrieval.py` — Top-k 検索

**クラス: `FAISSRetriever`**

- L2 正規化ベクトルの内積 = コサイン類似度
- 純 numpy 実装（macOS での FAISS+PyTorch の OpenMP 競合を回避）
- `exclude_self=True` で訓練時に自サンプルを除外

```python
retriever = FAISSRetriever(all_x)              # (N, T) 知識ベース構築
I = retriever.retrieve(x.numpy(), k=15,
                       exclude_self=True,
                       self_indices=idx.numpy())  # → (B, k) インデックス
```

---

### `cross_rag/dataset.py` — ForecastDataset

CSVから時系列を読み込み、スライディングウィンドウで `(x, y, idx)` を生成する。

| 要素 | shape | 内容 |
|---|---|---|
| x | (seq_len,) | 入力コンテキスト |
| y | (pred_len,) | 予測ターゲット |
| idx | int | 知識ベース構築時のインデックス（自己除外用） |

- ETT データセット: train/val/test = 60% / 20% / 20%
- その他: 70% / 15% / 15%
- Z-score 正規化（各 split 内で独立に計算）

---

### `train.py` — 学習スクリプト

```
1. 訓練データから知識ベース (all_x, all_y) を構築
2. FAISSRetriever で cosine インデックスを構築
3. 各バッチ:
   a. クエリ (x, y, idx) をサンプル
   b. Top-k を検索（自己除外あり）
   c. CrossRAG 順伝播 → MSE 損失
   d. 学習可能パラメータのみ逆伝播 (AdamW)
4. eval_freq ステップごとに val MSE / MAE を表示
5. save_freq ステップごとにチェックポイントを保存
```

---

### `evaluate.py` — 評価スクリプト

学習済みチェックポイントを読み込み、test / val / train split に対してゼロショット評価を行う。  
`--kb-path` で知識ベースを別データセットに変えることで **cross-dataset ゼロショット**（論文 Table 7 の設定）も再現できる。

---

## 論文との対応

| 論文の要素 | 実装箇所 |
|---|---|
| データ空間コサイン検索 (Section 3.1) | `FAISSRetriever` |
| 入力・出力両方を検索 (Section 3.2) | `proj_x`, `proj_y` |
| Query-Retrieval Cross-Attention (Eq. 2-3) | `CrossRAG.cross_attn + ffn_cross` |
| Retrieval Self-Attention (Eq. 4-5) | `CrossRAG.self_attn + ffn_self` |
| 融合 z = λc̃ + (1-λ)s̃ (Eq. 6) | `CrossRAG.forward` |
| バックボーン凍結 (Section 3.3) | `backbone.requires_grad = False` |
| Chronos-Bolt バックボーン (Section 4.1) | `ChronosBoltBackbone` |
| 自己除外検索 (Section 3.1) | `FAISSRetriever.retrieve(..., exclude_self=True)` |

---

## インストール

```bash
pip3 install torch numpy pandas chronos-forecasting --break-system-packages
```

---

## 実行方法

### train.py オプション一覧

重要度: ★★★ 必ず確認する　／　★★☆ 状況によって変える　／　★☆☆ 基本触らなくていい

#### データ

| 重要度 | オプション | デフォルト | 説明 |
|:---:|---|---|---|
| ★★★ | `--data-path` | `./datasets/ETT-small/ETTh1.csv` | 使う CSV のパス |
| ★★☆ | `--target-col` | `OT` | 予測対象カラム名 |
| ★★☆ | `--seq-len` | `512` | 入力コンテキスト長 T（論文設定） |
| ★★☆ | `--pred-len` | `64` | 予測ホライズン L（論文設定） |
| ★☆☆ | `--stride` | `1` | スライディングウィンドウのストライド |

#### バックボーン

| 重要度 | オプション | デフォルト | 説明 |
|:---:|---|---|---|
| ★★☆ | `--backbone` | `chronos` | `chronos` または `simple` |
| ★★☆ | `--chronos-model` | `amazon/chronos-bolt-base` | Chronos-Bolt のサイズ（tiny/mini/small/base） |
| ★☆☆ | `--d-model` | `256` | `--backbone simple` のときの d_model |
| ★☆☆ | `--patch-size` | `16` | `--backbone simple` のときのパッチサイズ |
| ★☆☆ | `--backbone-layers` | `3` | `--backbone simple` のときのレイヤー数 |

#### Cross-RAG

| 重要度 | オプション | デフォルト | 説明 |
|:---:|---|---|---|
| ★★★ | `--k` | `15` | 検索するサンプル数（論文設定） |
| ★★☆ | `--lam` | `0.7` | 融合係数 λ（論文設定） |
| ★☆☆ | `--nhead` | `8` | アテンションのヘッド数 |
| ★☆☆ | `--dropout` | `0.2` | ドロップアウト率（論文設定） |

#### 学習

| 重要度 | オプション | デフォルト | 説明 |
|:---:|---|---|---|
| ★★★ | `--steps` | `10000` | 総学習ステップ数（論文設定） |
| ★★★ | `--output-dir` | `./checkpoints` | チェックポイントの保存先 |
| ★★☆ | `--batch-size` | `256` | バッチサイズ（論文設定） |
| ★★☆ | `--eval-freq` | `500` | N ステップごとに val MSE/MAE を表示 |
| ★★☆ | `--resume` | （なし） | 途中から再開する場合にチェックポイントのパスを指定 |
| ★☆☆ | `--lr` | `3e-4` | 学習率（論文設定） |
| ★☆☆ | `--weight-decay` | `0.01` | AdamW の重み減衰（論文設定） |
| ★☆☆ | `--save-freq` | `2000` | N ステップごとにチェックポイントを保存 |

---

### 実行例

#### 最小構成（論文デフォルト設定）

```bash
python3 train.py
```

`ETTh1 / OT / T=512 / L=64 / k=15 / Chronos-Bolt-base` で 10,000 ステップ学習する。

#### 軽量設定で動作確認

```bash
python3 train.py \
  --seq-len 96 \
  --pred-len 24 \
  --steps 1000 \
  --eval-freq 100
```

#### 別データセット（ETTm2）

```bash
python3 train.py --data-path ./datasets/ETT-small/ETTm2.csv
```

#### 小さいバックボーン（メモリ節約）

```bash
python3 train.py --chronos-model amazon/chronos-bolt-small
```

#### Simple バックボーン（Chronos なしで実行）

```bash
python3 train.py --backbone simple --seq-len 96 --pred-len 24
```

---

### evaluate.py オプション一覧

| オプション | デフォルト | 説明 |
|---|---|---|
| `--checkpoint` | （必須） | 読み込むチェックポイントのパス |
| `--data-path` | 学習時と同じ | 評価対象データセット |
| `--kb-path` | `--data-path` と同じ | 知識ベースに使うデータセット（cross-dataset 評価用） |
| `--target-col` | 学習時と同じ | 予測対象カラム名 |
| `--seq-len` | 学習時と同じ | 上書きしたい場合に指定 |
| `--pred-len` | 学習時と同じ | 上書きしたい場合に指定 |
| `--k` | 学習時と同じ | 上書きしたい場合に指定 |
| `--split` | `test` | 評価する split（train / val / test） |

#### 実行例

```bash
# test split で評価
python3 evaluate.py --checkpoint ./checkpoints/crossrag_final.pth

# ETTh1 で学習 → ETTh2 で cross-dataset ゼロショット評価
python3 evaluate.py \
  --checkpoint ./checkpoints/crossrag_final.pth \
  --data-path ./datasets/ETT-small/ETTh2.csv \
  --kb-path ./datasets/ETT-small/ETTh1.csv
```

---

## デバイス対応

`cuda → mps (Apple Silicon) → cpu` の順に自動選択。  
Chronos-Bolt バックボーンは常に CPU で推論し、結果を学習デバイスに転送する。

---

## PCL 実装との主な違い

| 項目 | PCL（参考実装） | Cross-RAG（本実装） |
|---|---|---|
| タスク | 自己教師あり表現学習 | 時系列予測（回帰） |
| ラベル | 不要 | 予測ターゲット y |
| 損失関数 | ProtoNCE | MSE |
| 学習の単位 | エポック | ステップ（10,000 steps） |
| バックボーン | 全パラメータ学習 | 凍結（Chronos-Bolt） |
| 外部知識 | なし | 検索サンプル (R_x, R_y) |
| 評価 | t-SNE / クラスタ品質 | MSE / MAE |

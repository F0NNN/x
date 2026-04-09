# Phoenix RecSys — 生成式推薦系統技術文件

> 靈感來源：X/Twitter "Phoenix" 架構，基於 Candidate-Isolated Transformer 的兩階段推薦系統。本專案在複現其核心設計的基礎上，加入了多模態冷啟動、增量線上學習、系統化探索策略等改進。

---

## 目錄

1. [環境與依賴](#1-環境與依賴)
2. [專案結構總覽](#2-專案結構總覽)
3. [系統架構](#3-系統架構)
4. [兩套配置：完整 vs 小模型](#4-兩套配置完整-vs-小模型)
5. [模組詳解](#5-模組詳解)
6. [訓練流程](#6-訓練流程)
7. [推理流程](#7-推理流程)
8. [API 服務](#8-api-服務)
9. [離線評估](#9-離線評估)
10. [相較 X/Phoenix 的改進](#10-相較-xphoenix-的改進)
11. [常見問題](#11-常見問題)

---

## 1. 環境與依賴

### 基礎要求

| 項目 | 版本 |
|------|------|
| Python | >= 3.10 |
| 作業系統 | Windows / Linux / macOS |
| GPU（推薦） | NVIDIA GPU + CUDA 12.x，推薦 A100 / RTX 4090 |
| 記憶體 | >= 16 GB RAM（小模型 >= 4 GB 即可） |

### 安裝方式

**方式一：requirements.txt（推薦用於移植）**

```bash
# CPU 環境
pip install -r requirements.txt

# GPU 環境（CUDA 12.x）
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-gpu.txt
```

**方式二：pyproject.toml**

```bash
pip install -e .             # 基礎安裝
pip install -e ".[gpu]"      # 含 GPU 加速（faiss-gpu + onnxruntime-gpu）
pip install -e ".[streaming]" # 含 Kafka 串流
pip install -e ".[dev]"      # 含 pytest + ruff + mypy
```

### 核心依賴說明

| 套件 | 用途 | 使用位置 |
|------|------|---------|
| `torch >= 2.2` | 深度學習框架 | 所有模型訓練與推論 |
| `faiss-cpu` / `faiss-gpu` | 近似最近鄰搜索 | 召回階段 ANN index |
| `polars >= 0.20` | 高效資料處理（取代 pandas） | 資料生成、特徵載入 |
| `fastapi + uvicorn` | HTTP 服務 | `src/serving/api.py` |
| `structlog` | 結構化日誌 | 全域 |
| `pyyaml` | 配置解析 | `configs/*.yaml` |
| `duckdb` | 嵌入式資料庫 | 特徵回填（可選） |
| `redis` | 即時特徵存儲 | 生產服務（可選） |
| `sentence-transformers` | 文字嵌入（384d） | 多模態冷啟動 |
| `open-clip-torch` | 圖片嵌入（512d） | 多模態冷啟動 |
| `onnxruntime` | 模型匯出加速 | ONNX 部署 |
| `prometheus-client` | 服務監控 | 生產指標 |

> **注意**：`sentence-transformers`、`open-clip-torch`、`redis`、`duckdb` 在小模型 CPU 測試流程中不是必要的。最小可運行依賴為：`torch`、`faiss-cpu`、`polars`、`pyarrow`、`pyyaml`、`structlog`、`numpy`。

---

## 2. 專案結構總覽

```
phoenix-recsys/
├── pyproject.toml                        # 專案設定與依賴
├── run.py                                # 跨平台任務執行器（替代 Makefile）
├── requirements.txt                      # pip 依賴（CPU 通用）
├── requirements-gpu.txt                  # GPU 額外依賴
├── docker-compose.yml                    # Docker 環境（Redis + API）
│
├── configs/                              # 配置檔
│   ├── model_config.yaml                 #   完整模型超參數（GPU 訓練）
│   ├── model_config_small.yaml           #   小模型超參數（CPU 快速測試）
│   ├── serving_config.yaml               #   服務設定
│   └── feature_config.yaml               #   特徵定義
│
├── src/                                  # 核心原始碼
│   ├── data/                             #   資料處理
│   │   ├── dataset.py                    #     RetrievalDataset + RankingDataset
│   │   ├── event_schema.py               #     Pydantic 事件結構定義
│   │   ├── negative_sampling.py          #     InBatch + Hard 負樣本採樣
│   │   ├── feature_engineering.py        #     特徵工程工具
│   │   └── stream_processor.py           #     Kafka 串流消費（可選）
│   │
│   ├── models/                           #   模型定義
│   │   ├── towers/                       #     雙塔共用元件
│   │   │   ├── shared_layers.py          #       FeatureEmbedding / MLP / GatedFusion / SequenceEncoder
│   │   │   ├── user_tower.py             #       使用者塔
│   │   │   └── item_tower.py             #       物品塔（含多模態融合）
│   │   ├── retrieval/                    #     召回模型
│   │   │   ├── two_tower.py              #       雙塔 + InfoNCE loss
│   │   │   └── ann_index.py              #       FAISS 索引管理
│   │   ├── ranking/                      #     精排模型
│   │   │   ├── attention.py              #       候選隔離注意力（核心創新）
│   │   │   ├── isolated_transformer.py   #       完整精排 Transformer
│   │   │   ├── multi_task_heads.py       #       8 任務預測頭
│   │   │   └── fusion.py                #       多任務分數融合
│   │   ├── multimodal/                   #     多模態編碼
│   │   │   ├── clip_encoder.py           #       CLIP 圖片編碼器
│   │   │   └── content_embedder.py       #       統一內容嵌入管道
│   │   └── cold_start/                   #     冷啟動處理
│   │       ├── meta_learner.py           #       MAML 元學習
│   │       └── popularity_fallback.py    #       熱門內容降級
│   │
│   ├── training/                         #   訓練管道
│   │   ├── trainer.py                    #     BaseTrainer（通用訓練迴圈）
│   │   ├── retrieval_trainer.py          #     召回訓練器
│   │   ├── ranking_trainer.py            #     精排訓練器
│   │   ├── losses.py                     #     InfoNCE / MultiTaskLoss / Focal
│   │   ├── metrics.py                    #     Recall / NDCG / AUC / ECE
│   │   └── online_updater.py            #     增量線上學習
│   │
│   ├── features/                         #   特徵存儲（生產用）
│   │   ├── feature_store.py              #     統一特徵讀取介面
│   │   ├── redis_store.py                #     Redis 即時特徵
│   │   ├── batch_store.py                #     DuckDB 批次特徵
│   │   └── feature_registry.py           #     特徵元資料
│   │
│   ├── serving/                          #   線上服務
│   │   ├── api.py                        #     FastAPI 路由（POST + GET）
│   │   ├── orchestrator.py               #     推薦管道編排器
│   │   ├── retrieval_service.py          #     召回服務封裝
│   │   ├── ranking_service.py            #     精排服務封裝
│   │   ├── cache.py                      #     三層快取
│   │   └── exploration.py                #     探索策略
│   │
│   └── utils/                            #   工具
│       ├── config.py                     #     YAML 配置載入
│       ├── logging.py                    #     結構化日誌
│       └── monitoring.py                 #     Prometheus 指標
│
├── scripts/                              # 工具腳本
│   ├── generate_synthetic_data.py        #   生成合成資料
│   ├── build_index.py                    #   建立 FAISS 索引
│   ├── export_onnx.py                    #   匯出模型（PyTorch / ONNX）
│   ├── inference.py                      #   獨立推理腳本
│   ├── evaluate_offline.py               #   離線評估
│   └── backfill_features.py              #   DuckDB 特徵回填（可選）
│
├── tests/                                # 測試
│   ├── test_models/
│   │   ├── test_two_tower.py             #   雙塔模型測試
│   │   └── test_ranking.py              #   精排 + 隔離性測試
│   ├── test_serving/
│   └── test_data/
│
├── data/                                 # 完整資料（10K 用戶 × 50K 物品）
│   ├── train/                            #   *.parquet
│   └── val/
├── data_small/                           # 小規模資料（200 用戶 × 1K 物品）
│   ├── train/
│   └── val/
│
├── checkpoints/                          # 訓練 checkpoint
│   ├── retrieval/best_model.pt
│   └── ranking/best_model.pt
│
└── models/                               # 服務用模型產出
    ├── retrieval/faiss.index
    └── ranking/ranker.pt
```

---

## 3. 系統架構

### 3.1 全景圖

```
┌─────────────────────────────────────────────────────────────────────┐
│                        API 服務層                                    │
│           POST /recommend    GET /recommend/{user_id}               │
│                    GET /health                                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐  ┌────────────┐  ┌──────────────┐  ┌──────────┐  │
│  │ 1. 特徵擷取   │  │ 2. 召回     │  │ 3. 精排       │  │ 4. 重排   │  │
│  │ FeatureStore │→│ Retrieval  │→│ Ranking      │→│ Rerank   │  │
│  │ Redis+DuckDB │  │ ANN Search │  │ Isolated     │  │ MMR+探索 │  │
│  │  < 5ms       │  │  < 15ms    │  │ Transformer  │  │  < 2ms   │  │
│  │              │  │  ~500候選   │  │  < 20ms      │  │  top-30  │  │
│  └──────────────┘  └────────────┘  │  ~100候選     │  └──────────┘  │
│                                     └──────────────┘                 │
│                      目標 P95 延遲 < 50ms                             │
├─────────────────────────────────────────────────────────────────────┤
│                      三層快取 (cache.py)                              │
│  L1: 物品嵌入快取 (FAISS 索引常駐記憶體)                               │
│  L2: 使用者上下文 KV-Cache (Redis, TTL=5min)                         │
│  L3: 排序分數快取 (Redis, TTL=1min)                                   │
├─────────────────────────────────────────────────────────────────────┤
│                     離線訓練管道                                       │
│  每日: 召回全量訓練 → 重建索引 → 精排全量訓練 → 匯出模型               │
│  每10min: 增量線上學習（凍結骨幹，僅更新頂層）                          │
└─────────────────────────────────────────────────────────────────────┘
```

### 3.2 兩大核心階段

| 階段 | 模型 | 輸入 | 輸出 | 延遲目標 |
|------|------|------|------|---------|
| **召回 (Retrieval)** | Two-Tower + FAISS | 使用者特徵 | Top-500 候選 + 相似度分數 | < 15ms |
| **精排 (Ranking)** | Isolated Transformer | 使用者特徵 + 候選特徵 | Top-30 + 8 維任務分數 | < 20ms |

**召回**：雙塔模型將使用者和物品各自編碼為向量（完整配置 128 維），透過 FAISS ANN 從百萬級物品庫中檢索 Top-500 候選。

**精排**：候選隔離 Transformer 對候選進行多任務打分（8 個任務：點擊、按讚、回覆、分享、追蹤、負面反饋、停留時間、閱讀深度），加權融合為最終排名。

---

## 4. 兩套配置：完整 vs 小模型

`run.py` 支援 `--small` 旗標切換配置。**兩者用的是完全相同的模型代碼**，僅超參數不同：

| 維度 | 完整 (`model_config.yaml`) | 小模型 (`model_config_small.yaml`) |
|------|---------------------------|-----------------------------------|
| **用途** | GPU 正式訓練 | CPU 快速驗證流程 |
| **數據規模** | 10,000 用戶 / 50,000 物品 | 200 用戶 / 1,000 物品 |
| **數據目錄** | `data/` | `data_small/` |
| **Embedding 維度** | 128 | 32 |
| **Transformer 層數** | 召回 2 層 / 精排 6 層 | 各 1 層 |
| **注意力頭數** | 召回 4 / 精排 8 | 各 2 |
| **Hidden dim** | 召回 128 / 精排 512 | 各 32 |
| **Batch size** | 召回 4096 / 精排 256 | 召回 64 / 精排 8 |
| **訓練輪數** | 召回 10 / 精排 5 | 召回 3 / 精排 2 |
| **歷史序列長度** | 50 | 5 |
| **排序訓練樣本上限** | 無限制 | 200 |
| **索引類型** | IVF-PQ (nlist=4096) | Flat（精確搜索） |
| **多模態融合** | 開啟 (text + image) | 關閉 |
| **全流程耗時** | 需 GPU，數小時 | CPU 數分鐘 |

```bash
# 小模型（驗證流程用）
python run.py all --small

# 完整模型（正式訓練）
python run.py all
```

小模型跑通 = 整個流程和模型結構驗證無誤。移到 GPU 去掉 `--small` 即可正式訓練。

---

## 5. 模組詳解

### 5.1 資料模組 `src/data/`

#### `dataset.py` — PyTorch Dataset

提供兩個 Dataset 類：

**`RetrievalDataset`**：
- 從 `interactions.parquet` 載入使用者-物品互動對
- 自動建構使用者歷史序列（按 timestamp 排序，取最近 N 條）
- 支援載入預計算的 `text_embeddings.npy` / `image_embeddings.npy`
- 負樣本不在 Dataset 層產生，而是在訓練時用 **in-batch negatives**

**`RankingDataset`**：
- 從 `ranking_samples.parquet` 載入帶有 8 個多任務標籤的樣本
- 標籤：click、like、reply、share、follow、negative、dwell_time、scroll_depth
- 支援 `max_samples` 參數限制資料量（小模型用）

#### `event_schema.py` — 資料結構

用 Pydantic 定義所有資料結構：`UserEvent`（行為事件）、`TrainingSample`（訓練樣本）、`UserProfile`（使用者側特徵）、`ItemProfile`（物品側特徵）。同時用於資料驗證和 Kafka 事件反序列化。

#### `negative_sampling.py` — 負樣本策略

- **`InBatchNegativeSampler`**：同 batch 其他物品作為負樣本（高效，自然產生 hard negatives）
- **`HardNegativeSampler`**：透過 ANN 索引找到與使用者嵌入接近但未互動的物品，混合隨機負樣本

#### `feature_engineering.py` — 特徵工程

工具函式集：年齡分桶、對數轉換、Z-score 正規化、即時特徵計算（最近 1 小時的互動統計）。

#### `stream_processor.py` — 串流處理

Kafka 消費者，即時消費使用者行為事件並觸發特徵更新回呼。需安裝 `confluent-kafka`。生產環境用，本地測試不需要。

### 5.2 模型模組 `src/models/`

#### 5.2.1 共用層 `towers/shared_layers.py`

所有模型共用的基礎元件：

| 元件 | 作用 | 細節 |
|------|------|------|
| **FeatureEmbedding** | 嵌入表 | Xavier 初始化，支援 padding_idx |
| **MLP** | 多層感知器 | 可配置層數、BatchNorm、Dropout、啟動函數 (ReLU/GELU/SiLU) |
| **GatedFusion** | 門控融合層 | 接收多個等維向量，學習 softmax 權重自適應融合。**關鍵差異化元件**——即使某個模態缺失，其他模態仍能提供有效表示 |
| **SequenceEncoder** | 序列編碼器 | Transformer Encoder + padding mask + mean pooling |

#### 5.2.2 使用者塔 `towers/user_tower.py`

將使用者所有特徵編碼為一個 **L2 正規化向量**：

```
1. 靜態特徵：user_id + age_bucket + gender + locale → Embedding → 拼接 → MLP
2. 序列特徵：最近 N 次互動 item_id → Embedding → Transformer Encoder → mean pooling
3. 融合：拼接 [靜態 + 序列] → MLP → L2 正規化 → 輸出向量
```

完整配置輸出 128 維，小模型 32 維。

#### 5.2.3 物品塔 `towers/item_tower.py`

將物品特徵 + 內容嵌入編碼為 **L2 正規化向量**，冷啟動改進核心：

```
1. ID 嵌入：item_id → Embedding
2. 文字嵌入：sentence-transformer 384d → Linear 投影
3. 圖片嵌入：CLIP 512d → Linear 投影
4. GatedFusion：自適應融合 (id + text + image)
5. 屬性特徵：category + language + 統計指標 → MLP
6. 最終：拼接 [融合向量 + 屬性] → MLP → L2 正規化 → 輸出向量
```

**冷啟動優勢**：新物品即使沒有行為數據（ID 嵌入未訓練），文字和圖片嵌入仍能提供語義表示。

> 小模型配置下 `use_multimodal: false`，跳過文字/圖片嵌入，僅用 ID + 屬性。

#### 5.2.4 雙塔召回模型 `retrieval/two_tower.py`

組合 UserTower + ItemTower，用**對稱 InfoNCE 損失**訓練：

```
給定 batch 的 B 對 (user, item)：
  → 計算 B×B 相似度矩陣 S = user_emb @ item_emb.T / τ
  → 正樣本在對角線，非對角線為 in-batch 負樣本
  → loss = (CE(S, labels) + CE(S.T, labels)) / 2
  → τ = 0.05（溫度參數，控制分布尖銳度）
```

推論時只需 UserTower + FAISS 索引，ItemTower 用於離線預計算物品嵌入。

#### 5.2.5 ANN 索引 `retrieval/ann_index.py`

封裝 FAISS 索引：

| 索引類型 | 適用場景 | 配置 |
|---------|---------|------|
| **Flat** | 小規模/開發測試 | 精確搜索，小模型預設 |
| **IVF-PQ** | 生產環境 | nlist=4096, m=16, nprobe=64，完整配置預設 |

主要方法：`build()` 建立索引、`search()` Top-K 搜索、`save()`/`load()` 持久化。

#### 5.2.6 候選隔離注意力 `ranking/attention.py`

**本系統的核心架構創新**，直接來自 X/Phoenix。

**注意力 mask 結構：**

```
Token 序列: [U_1 ... U_Lu | C1_1 ... C1_Lc | C2_1 ... C2_Lc | ... | CK_Lc]

注意力規則:
  U tokens  → 可 attend 所有 U（完整雙向自注意力）
  Ci tokens → 可 attend 所有 U + Ci 自身（cross-attention + self-attention）
  Ci tokens → 不可 attend Cj（i != j）（隔離！）
```

實現方式：構建 `(L_total, L_total)` 的 additive mask，可 attend 位置為 0，不可 attend 位置為 `-inf`。

**三大保證：**

| 保證 | 意義 | 生產價值 |
|------|------|---------|
| **分數一致性** | 候選 A 的分數不受同 batch 其他候選影響 | 結果可複現、可解釋 |
| **快取友善** | 使用者上下文 KV-cache 跨候選複用 | ~40% 推論加速 |
| **公平性** | 排名不因候選組合變化 | A/B 測試結果可信 |

提供三個函式：
- `build_isolated_attention_mask` — 單樣本基礎版
- `build_isolated_attention_mask_batched` — 批次版
- `build_causal_isolated_mask` — 因果變體（自迴歸生成場景）

**隔離性驗證**：`tests/test_models/test_ranking.py` 中 `test_candidate_isolation` 測試——改變一個候選的特徵，驗證其他候選的分數不變。

#### 5.2.7 精排 Transformer `ranking/isolated_transformer.py`

完整的 Candidate-Isolated Transformer 排序器：

**FeatureTokenizer**（將異構特徵轉為 token 序列）：
- 類別特徵 → Embedding lookup，每個特徵一個 token
- 數值特徵 → Linear 投影為一個 token
- 特殊 token：`[USER]` 標記使用者段起始、`[SEP]` 分隔歷史、`[CAND]` 標記候選起始
- 使用者歷史 → item_id Embedding + 位置編碼

**前向流程：**
```
① Tokenize 使用者上下文 → (B, L_u, d)
② Tokenize K 個候選 → 各 (B, L_c, d)
③ 拼接為 (B, L_u + K × L_c, d)
④ 套用隔離注意力 mask → Transformer → LayerNorm
⑤ 提取每個候選的 [CAND] token → (B, K, d)
⑥ 送入多任務預測頭 → 8 個任務的分數
⑦ ScoreFusion → 加權合併為最終排名分數
```

Transformer 骨幹使用 **Pre-LN**（更穩定的訓練），GELU 啟動。

#### 5.2.8 多任務預測頭 `ranking/multi_task_heads.py`

8 個獨立的預測頭，每個結構為 `Linear(d→d/4) → ReLU → Dropout → Linear(d/4→1)`：

| 任務 | 類型 | 說明 | 訓練 loss |
|------|------|------|----------|
| click | 二元 | 點擊機率 | BCE |
| like | 二元 | 按讚機率 | BCE |
| reply | 二元 | 回覆機率 | BCE |
| share | 二元 | 分享機率 | BCE |
| follow | 二元 | 追蹤機率 | BCE |
| negative | 二元 | 負面反饋機率 | BCE |
| dwell_time | 迴歸 | 停留時間（秒） | Huber |
| scroll_depth | 迴歸 | 閱讀深度 (0-1) | Huber |

#### 5.2.9 分數融合 `ranking/fusion.py`

```
final_score = w_click × σ(click) + w_like × σ(like) + w_reply × σ(reply)
            + w_share × σ(share) + w_follow × σ(follow)
            + w_negative × σ(negative)         ← 負權重，懲罰負面內容
            + w_dwell × ReLU(dwell_time)
            + w_scroll × ReLU(scroll_depth)
```

權重定義在 `configs/model_config.yaml` 的 `ranking.task_weights` 中：

```yaml
task_weights:
  click: 1.0
  like: 3.0      # 按讚比點擊更有價值
  reply: 5.0     # 回覆/分享表示深度參與
  share: 5.0
  follow: 8.0    # 追蹤是最強的正面信號
  negative: -10.0 # 強烈懲罰可能被隱藏/檢舉的內容
  dwell_time: 0.5
  scroll_depth: 0.3
```

#### 5.2.10 多模態編碼 `multimodal/`

- **`clip_encoder.py`**：封裝 OpenCLIP ViT-B/32，提供 `encode_images()` 和 `encode_texts()`，輸出 512 維正規化嵌入。作為**離線預處理**步驟使用。
- **`content_embedder.py`**：統一管道，組合 sentence-transformers（文字→384d）和 CLIP（圖片→512d），一鍵為所有物品預計算嵌入。

#### 5.2.11 冷啟動 `cold_start/`

- **`meta_learner.py`**：MAML 風格元學習。訓練輕量 adapter 的初始化參數，使其在 3-5 次互動後快速適配新使用者。
- **`popularity_fallback.py`**：零互動使用者的降級策略。基於全域熱門度 + locale 偏好 + 時間衰減。

### 5.3 訓練模組 `src/training/`

#### `trainer.py` — BaseTrainer

封裝通用訓練迴圈：
- **優化器**：AdamW（帶 weight decay）
- **排程器**：OneCycleLR（含 warmup 階段）
- **梯度裁剪**：預設 max_norm=1.0
- **日誌**：每 100 步記錄 loss + lr
- **驗證**：每 epoch 結束時在驗證集上評估
- **儲存**：自動保存驗證 loss 最低的 checkpoint

子類只需覆寫 `train_step(batch)` 和 `val_step(batch)`。

#### `retrieval_trainer.py` — 召回訓練器

- 繼承 BaseTrainer
- `train_step`：呼叫 `TwoTowerModel.forward()` → InfoNCE loss + batch accuracy
- Windows 兼容：`num_workers=0`（避免多進程問題）、`pin_memory=False`
- 入口：`python -m src.training.retrieval_trainer --config <yaml>`

#### `ranking_trainer.py` — 精排訓練器

- 繼承 BaseTrainer
- 將 flat batch 重組為 `(user_features, candidate_features, labels)` 送入排序器
- 使用 `MultiTaskLoss` + **Uncertainty Weighting**（基於不確定性自動平衡 8 任務的損失，學習每個任務的 log-variance）
- 注意：`MultiTaskLoss` 的參數（`log_vars`）在 BaseTrainer 構造前附加到 model，確保加入優化器

#### `losses.py` — 損失函數

| 損失 | 用於 | 說明 |
|------|------|------|
| **InfoNCELoss** | 召回訓練 | 對稱 NT-Xent，溫度 τ=0.05，in-batch negatives |
| **MultiTaskLoss** | 精排訓練 | BCE（二元任務）+ Huber（迴歸任務），可選 Focal Loss + Uncertainty Weighting |

**Uncertainty Weighting**：每個任務 i 學一個 log-variance `s_i`，最終 loss = Σ (loss_i / (2 × exp(s_i)) + s_i / 2)。損失大的任務自動降權，避免單一任務主導梯度。

#### `metrics.py` — 評估指標

- `recall_at_k`：Top-K 命中率
- `ndcg_at_k`：排名品質
- `auc_score`：二元分類 AUC
- `calibration_error`：預測機率校準誤差 (ECE)

#### `online_updater.py` — 增量線上學習

```
凍結部分（~70% 參數）：Feature Tokenizer + 前 N-2 層 Transformer
更新部分（~30% 參數）：最後 2 層 + 8 個預測頭
學習率：離線 lr × 0.1
頻率：每 10 分鐘
重置：每日全量訓練後 sync_from_offline()
```

### 5.4 特徵存儲模組 `src/features/`

> **注意**：目前的 `orchestrator.py` 直接從 parquet 載入特徵，不依賴 Redis 或 DuckDB。此模組為生產環境準備。

| 檔案 | 作用 |
|------|------|
| **`feature_store.py`** | 統一讀取介面，聚合 Redis（即時）+ DuckDB（批次） |
| **`redis_store.py`** | Redis 後端：即時特徵 (Hash, TTL=1h) + KV-cache (TTL=5min) + 分數快取 (TTL=1min) |
| **`batch_store.py`** | DuckDB 後端：user_features + item_features + embeddings 三張表 |
| **`feature_registry.py`** | 從 `feature_config.yaml` 載入特徵元資料 |

### 5.5 服務模組 `src/serving/`

#### `api.py` — FastAPI 路由

三個端點：

| 端點 | 方法 | 用途 |
|------|------|------|
| `/recommend` | POST | 正式推薦請求，JSON body：`{user_id, num_results, exclude_item_ids}` |
| `/recommend/{user_id}` | GET | 瀏覽器快速測試，`?top_k=10` |
| `/health` | GET | 健康檢查，顯示 retrieval / ranker 是否載入 |

啟動時透過 lifespan 初始化 `RecommendationOrchestrator`，從 `MODEL_CONFIG` 環境變數或預設 `configs/model_config_small.yaml` 載入配置。

#### `orchestrator.py` — 推薦管道編排器

**核心編排流程**（`from_config()` 初始化）：

```
1. 載入配置 (model_config.yaml)
2. 載入 TwoTowerModel (from checkpoints/retrieval/best_model.pt)
3. 載入 FAISS Index (from models/retrieval/faiss.index)
4. 載入 IsolatedTransformerRanker (from checkpoints/ranking/best_model.pt)
5. 載入輔助資料 (items.parquet, interactions.parquet, users.parquet)
```

**`recommend()` 方法**：
```
① 建構使用者特徵 batch（from parquet 資料）
② 使用者塔編碼 → 128d 向量
③ FAISS ANN 搜索 → 候選列表
④ 過濾已看過的物品
⑤ 精排打分（如有 ranker）→ 多任務分數 + 融合分數
⑥ 排序返回 Top-N
```

直接從訓練 checkpoint 載入模型，不依賴外部服務（Redis/DuckDB），本地即可完整運行。

#### 其他服務元件

| 檔案 | 作用 | 當前狀態 |
|------|------|---------|
| **`retrieval_service.py`** | 召回服務封裝 | 生產用，本地測試由 orchestrator 直接處理 |
| **`ranking_service.py`** | 精排服務（PyTorch / ONNX 雙後端） | 生產用 |
| **`cache.py`** | 三層快取管理 | 需 Redis |
| **`exploration.py`** | Thompson Sampling + 擾動 + 探索位 | 生產用 |

### 5.6 工具模組 `src/utils/`

| 檔案 | 作用 |
|------|------|
| **`config.py`** | YAML 配置載入：`get_model_config()`、`get_serving_config()`、`get_feature_config()` |
| **`logging.py`** | 基於 structlog 的結構化日誌，ISO 時間戳 + 鍵值對格式 |
| **`monitoring.py`** | Prometheus 指標：延遲直方圖、請求計數、快取命中率、活躍用戶 Gauge |

### 5.7 腳本 `scripts/`

#### `generate_synthetic_data.py` — 資料生成

生成具有真實統計分布的合成資料：

| 分布 | 套用對象 |
|------|---------|
| 冪律 (Zipf) | 使用者活動度 |
| Pareto | 物品受歡迎度 |
| Beta | 按讚率、回覆率、分享率 |
| 條件概率 | 標籤間相關性（如按讚以點擊為前提） |
| K-means 群落 | 文字/圖片嵌入的聚類結構 |

輸出檔案：

```
data[_small]/
├── train/
│   ├── users.parquet           # 使用者特徵
│   ├── items.parquet           # 物品特徵
│   ├── interactions.parquet    # 互動記錄（含時間戳）
│   ├── ranking_samples.parquet # 精排訓練樣本（含 8 個標籤）
│   └── embeddings/
│       ├── text_embeddings.npy  # 384 維
│       └── image_embeddings.npy # 512 維
└── val/
    └── (同上結構)
```

#### `build_index.py` — 建立 FAISS 索引

載入訓練好的 TwoTowerModel → 所有物品通過 ItemTower 編碼 → 建立 FAISS 索引 → 保存。

#### `export_onnx.py` — 模型匯出

支援兩種格式：
- PyTorch checkpoint（`ranker.pt`）
- ONNX（可選 INT8 動態量化加速 CPU 推論）

注意：使用 `strict=False` 載入 checkpoint，因為訓練時的 `_criterion.log_vars.*` 鍵不在模型結構中。

#### `inference.py` — 獨立推理

`RecommendationEngine` 類載入所有模型，運行完整推理流程並 pretty-print 結果：

```bash
python scripts/inference.py --user-id 42 --top-k 10 --config configs/model_config_small.yaml
```

輸出示例：
```
Rank 1: Item 738  score=1.2345
  p_click=0.82  p_like=0.31  p_reply=0.05  ...
  category=12  language=3
```

#### `evaluate_offline.py` — 離線評估

在驗證集上評估：
- 召回：in-batch Recall@K、Top-1 accuracy
- 精排：各任務 AUC、校準誤差

#### `backfill_features.py` — 特徵回填

將 parquet 資料導入 DuckDB。**當前流程不需要**——orchestrator 直接從 parquet 載入。為接入生產特徵存儲預留。

---

## 6. 訓練流程

### 6.1 完整管線

用 `run.py` 一鍵執行，或分步執行：

```
Step 1: generate-data      生成合成訓練資料
    ↓                      → data[_small]/train/  data[_small]/val/
Step 2: train-retrieval    訓練雙塔召回模型
    ↓                      → checkpoints/retrieval/best_model.pt
Step 3: build-index        編碼物品 + 建 FAISS 索引
    ↓                      → models/retrieval/faiss.index
Step 4: train-ranking      訓練候選隔離 Transformer
    ↓                      → checkpoints/ranking/best_model.pt
Step 5: export             匯出服務用模型
    ↓                      → models/ranking/ranker.pt
Step 6: inference          測試推薦結果
                           → 終端顯示 Top-K 推薦
```

```bash
# 全流程
python run.py all              # 完整配置（GPU）
python run.py all --small      # 小模型（CPU 快速測試）

# 分步執行
python run.py generate-data --small
python run.py train-retrieval --small
python run.py build-index --small
python run.py train-ranking --small
python run.py export --small
python run.py inference --small --user-id 42
```

### 6.2 各步驟詳解

#### Step 1：資料生成

```bash
python run.py generate-data [--small]
```

完整版：10,000 用戶、50,000 物品、~100K 互動
小模型：200 用戶、1,000 物品、~1K 互動

#### Step 2：召回模型訓練

```
輸入：interactions.parquet + users.parquet + items.parquet [+ embeddings/*.npy]
流程：
  ① RetrievalDataset 載入互動對
  ② TwoTowerModel 前向：user_emb (B, d), item_emb (B, d)
  ③ InfoNCE loss：B×B 相似度矩陣，對角線為正樣本
  ④ AdamW + OneCycleLR + gradient clip
  ⑤ 每 epoch 驗證 batch accuracy
  ⑥ 保存最佳 checkpoint
輸出：checkpoints/retrieval/best_model.pt
```

#### Step 3：建立索引

```
輸入：best_model.pt + items 資料
流程：所有物品 → ItemTower → (N, d) 嵌入矩陣 → FAISS index
輸出：models/retrieval/faiss.index
```

#### Step 4：精排模型訓練

```
輸入：ranking_samples.parquet + users.parquet + items.parquet
流程：
  ① RankingDataset 載入多任務標籤樣本
  ② IsolatedTransformerRanker：
     FeatureTokenizer → 隔離注意力 Transformer → 多任務預測頭
  ③ MultiTaskLoss：BCE（6 個二元任務）+ Huber（2 個迴歸任務）
     + Uncertainty Weighting（自動平衡任務損失）
  ④ 每 epoch 驗證各任務 AUC
輸出：checkpoints/ranking/best_model.pt
```

#### Step 5：模型匯出

```
輸入：best_model.pt
輸出：models/ranking/ranker.pt [+ ranker.onnx]
```

#### Step 6：推理測試

```
輸入：所有模型 + 用戶 ID
流程：特徵組裝 → 使用者編碼 → ANN 召回 → 精排打分 → 排序
輸出：Top-K 推薦列表 + 各任務分數
```

### 6.3 增量線上學習（生產環境）

```
頻率：每 10 分鐘
凍結：Feature Tokenizer + 前 N-2 層 Transformer（~70% 參數）
更新：最後 2 層 + 預測頭（~30% 參數）
學習率：離線 lr × 0.1
資料來源：Kafka 最新事件 mini-batch
重置：每日全量訓練後 sync_from_offline()
```

---

## 7. 推理流程

### 7.1 單次推薦請求

```
POST /recommend {"user_id": 42, "num_results": 10}
                    │
  ┌─────────────────▼──────────────────┐
  │  Step 1: 建構使用者特徵              │
  │  - profile: age_bucket, gender...  │
  │  - history: 最近 N 個互動 item_id   │
  │  - padding 至 max_seq_len          │
  └─────────────────┬──────────────────┘
                    │
  ┌─────────────────▼──────────────────┐
  │  Step 2: 召回                       │
  │  UserTower(user_batch) → 向量       │
  │  FAISS.search(向量, top_k=50~500)  │
  │  過濾已互動物品                      │
  └─────────────────┬──────────────────┘
                    │
  ┌─────────────────▼──────────────────┐
  │  Step 3: 精排（如有 ranker）         │
  │  IsolatedTransformerRanker(        │
  │    user_batch, cand_features       │
  │  ) → 8 任務分數 + 融合分數           │
  │  按融合分數排序                      │
  └─────────────────┬──────────────────┘
                    │
  ┌─────────────────▼──────────────────┐
  │  Response:                          │
  │  {                                  │
  │    "user_id": 42,                   │
  │    "items": [                       │
  │      {                              │
  │        "item_id": 738,              │
  │        "score": 1.2345,             │
  │        "p_click": 0.82,             │
  │        "p_like": 0.31,              │
  │        "category": 12               │
  │      }, ...                         │
  │    ],                               │
  │    "latency_ms": 38.5               │
  │  }                                  │
  └────────────────────────────────────┘
```

### 7.2 快取機制（生產環境）

候選隔離設計使三層快取特別有效：

```
L1: FAISS 索引常駐記憶體（物品嵌入快取）
L2: 使用者上下文 KV-cache (Redis, TTL=5min)
    → 使用者部分的 Transformer 計算只做一次，跨所有候選複用
    → 因為隔離性保證了使用者表示不受候選影響
L3: 候選分數快取 (Redis, TTL=1min)
    → 因為隔離性保證了分數不受其他候選影響
    → 同一 (user, item) 對的分數可直接複用
```

---

## 8. API 服務

### 8.1 啟動

```bash
# 方式一：run.py
python run.py serve [--small]

# 方式二：直接啟動
MODEL_CONFIG=configs/model_config_small.yaml uvicorn src.serving.api:app --host 127.0.0.1 --port 8000

# 方式三：Docker Compose（含 Redis）
docker-compose up
```

### 8.2 端點

**POST /recommend**（正式接口）
```bash
curl -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": 42, "num_results": 10}'
```

**GET /recommend/{user_id}**（瀏覽器測試）
```
http://127.0.0.1:8000/recommend/42?top_k=5
```

**GET /health**（健康檢查）
```json
{"status": "ok", "retrieval": true, "ranker": true}
```

**Swagger UI**
```
http://127.0.0.1:8000/docs
```

### 8.3 回應格式

```json
{
  "user_id": 42,
  "items": [
    {
      "item_id": 738,
      "score": 1.2345,
      "source": "retrieval",
      "p_click": 0.8234,
      "p_like": 0.3112,
      "category": 12
    }
  ],
  "latency_ms": 38.5
}
```

---

## 9. 離線評估

```bash
python run.py evaluate [--small]
```

### 評估內容

**召回模型**：
- Top-1 Accuracy：正樣本是否為最高分
- Recall@100 / @500：in-batch 近似

**精排模型**：
- 各二元任務 AUC
- 校準誤差 (ECE)

---

## 10. 相較 X/Phoenix 的改進

| 面向 | X/Phoenix 原始做法 | 本專案改進 |
|------|-------------------|-----------|
| **冷啟動** | 依賴 ID 嵌入累積，新物品推薦品質差 | GatedFusion 融合 CLIP 圖片 + sentence-transformer 文字嵌入；MAML 元學習暖啟動新用戶 |
| **模型骨幹** | Grok-1（xAI 專有，參數量大） | 輕量自定義 Transformer（6 層 d=512），可在消費級 GPU 運行 |
| **訓練方式** | 純離線批次訓練 | 離線 + 增量線上學習（每 10 分鐘更新頂層） |
| **探索機制** | 無明確策略 | Thompson Sampling + 排名擾動 + 專用探索位 |
| **服務效率** | Rust 原生實作 | Python + ONNX INT8 量化 + 三層快取（利用候選隔離的 KV-cache） |
| **多模態** | 純文字 | CLIP 圖片 + sentence-transformers 文字 |
| **多任務** | 未公開細節 | 8 任務預測 + Uncertainty Weighting 自動平衡 |
| **可移植性** | 需要 xAI 內部基礎設施 | 純 Python，CPU/GPU 均可運行，`--small` 數分鐘驗證 |

---

## 11. 常見問題

### Q: `--small` 和正式版有什麼區別？

模型結構完全相同，只是超參數（維度、層數、數據量）縮小。用於驗證流程能跑通。見[第 4 節](#4-兩套配置完整-vs-小模型)。

### Q: 重新生成資料後需要跑 `backfill_features.py` 嗎？

不需要。當前的 orchestrator 直接從 parquet 載入資料，不依賴 DuckDB。`backfill_features.py` 是為生產環境特徵存儲預留的。

### Q: Windows 上有什麼注意事項？

- DataLoader 使用 `num_workers=0`（自動處理）
- 所有腳本已包含 `os.chdir(PROJECT_ROOT)` 確保路徑正確
- 用 `run.py` 替代 Makefile

### Q: 如何移植到 GPU 環境？

```bash
# 1. 複製專案到 GPU 機器
# 2. 安裝 GPU 依賴
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-gpu.txt
# 3. 驗證
python -c "import torch; print(torch.cuda.is_available())"
# 4. 正式訓練（不加 --small）
python run.py all
```

### Q: 如何只重新訓練某一步？

```bash
python run.py train-retrieval    # 只訓練召回
python run.py train-ranking      # 只訓練精排
python run.py build-index        # 只重建索引
```

### Q: 如何自定義任務權重？

修改 `configs/model_config.yaml` 的 `ranking.task_weights`。權重越大表示該任務在最終排名中越重要，`negative` 使用負值進行懲罰。

### Q: 訓練 checkpoint 中的 `_criterion.log_vars.*` 是什麼？

這是 Uncertainty Weighting 學到的每個任務的 log-variance 參數。載入 checkpoint 時需要 `strict=False` 跳過這些鍵，因為它們附加在訓練過程中，不屬於模型結構本身。

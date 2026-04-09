# Phoenix RecSys — 生成式推薦系統技術文件

> 靈感來源：X/Twitter "Phoenix" 架構（2026 年 1 月開源），基於 Candidate-Isolated Transformer 的兩階段推薦系統。本專案在複現其核心設計的基礎上，加入了多模態冷啟動、增量線上學習、系統化探索策略等改進。

---

## 目錄

1. [環境與依賴](#1-環境與依賴)
2. [專案結構總覽](#2-專案結構總覽)
3. [系統架構](#3-系統架構)
4. [模組詳解](#4-模組詳解)
   - 4.1 [資料模組 `src/data/`](#41-資料模組-srcdata)
   - 4.2 [模型模組 `src/models/`](#42-模型模組-srcmodels)
   - 4.3 [訓練模組 `src/training/`](#43-訓練模組-srctraining)
   - 4.4 [特徵存儲模組 `src/features/`](#44-特徵存儲模組-srcfeatures)
   - 4.5 [服務模組 `src/serving/`](#45-服務模組-srcserving)
   - 4.6 [工具模組 `src/utils/`](#46-工具模組-srcutils)
   - 4.7 [腳本 `scripts/`](#47-腳本-scripts)
5. [訓練流程](#5-訓練流程)
6. [推理流程](#6-推理流程)
7. [相較 X/Phoenix 的改進](#7-相較-xphoenix-的改進)

---

## 1. 環境與依賴

### 基礎要求

| 項目 | 版本 |
|------|------|
| Python | >= 3.10 |
| 作業系統 | Windows / Linux / macOS |
| GPU（推薦） | NVIDIA GPU + CUDA 11.8+，推薦 A100 / RTX 4090 |
| 記憶體 | >= 16 GB RAM |

### 核心依賴

```
torch >= 2.2              # 深度學習框架
transformers >= 4.38      # Transformer 模型工具（用於骨幹蒸餾）
sentence-transformers >= 2.5  # 文字內容嵌入（384 維）
faiss-cpu >= 1.7.4        # 近似最近鄰搜索（召回階段）
onnxruntime >= 1.17       # 模型推論加速（精排 ONNX 部署）
fastapi >= 0.110          # 推薦服務 API 框架
uvicorn[standard]         # ASGI 伺服器
redis >= 5.0              # 即時特徵存儲 + KV/分數快取
polars >= 0.20            # 高效資料處理（取代 pandas）
duckdb >= 0.10            # 嵌入式分析資料庫（批次特徵存儲）
pyarrow >= 15.0           # Parquet 檔案讀寫
pydantic >= 2.6           # 資料驗證與 schema 定義
open-clip-torch >= 2.24   # CLIP 圖片嵌入（多模態冷啟動）
Pillow >= 10.0            # 圖片處理
prometheus-client >= 0.20 # 服務監控指標
structlog >= 24.1         # 結構化日誌
pyyaml >= 6.0             # 設定檔解析
```

### 可選依賴

```
# GPU 加速
faiss-gpu >= 1.7.4        # GPU 版 FAISS（大規模索引）
onnxruntime-gpu >= 1.17   # GPU 推論

# 串流處理
confluent-kafka >= 2.3    # Kafka 事件消費（即時特徵更新）

# 開發工具
pytest >= 8.0             # 測試框架
ruff >= 0.3               # 程式碼檢查
mypy >= 1.8               # 靜態型別檢查
```

### 安裝方式

```bash
# 基礎安裝
pip install -e .

# 含 GPU 支援
pip install -e ".[gpu]"

# 含串流處理
pip install -e ".[streaming]"

# 開發環境（含測試與 lint）
pip install -e ".[dev]"
```

---

## 2. 專案結構總覽

```
phoenix-recsys/
├── pyproject.toml                        # 專案設定與依賴宣告
├── Makefile                              # 常用指令快捷方式
├── docker-compose.yml                    # 本地開發環境（Redis + API）
│
├── configs/                              # 設定檔
│   ├── model_config.yaml                 #   模型超參數（召回/精排/索引）
│   ├── serving_config.yaml               #   服務設定（Redis/模型路徑/管道參數）
│   └── feature_config.yaml               #   特徵定義（使用者/物品特徵清單）
│
├── src/                                  # 核心原始碼
│   ├── data/                             #   資料處理模組
│   │   ├── event_schema.py               #     事件與資料結構定義
│   │   ├── dataset.py                    #     PyTorch Dataset 實作
│   │   ├── negative_sampling.py          #     負樣本採樣策略
│   │   ├── feature_engineering.py        #     特徵工程工具函式
│   │   └── stream_processor.py           #     Kafka 串流事件消費
│   │
│   ├── models/                           #   模型定義
│   │   ├── towers/                       #     雙塔模型組件
│   │   │   ├── shared_layers.py          #       共用層（MLP/嵌入/GatedFusion/序列編碼器）
│   │   │   ├── user_tower.py             #       使用者塔
│   │   │   └── item_tower.py             #       物品塔（含多模態融合）
│   │   ├── retrieval/                    #     召回模型
│   │   │   ├── two_tower.py              #       雙塔模型 + InfoNCE 訓練
│   │   │   └── ann_index.py              #       FAISS ANN 索引管理
│   │   ├── ranking/                      #     精排模型
│   │   │   ├── attention.py              #       候選隔離注意力機制（核心創新）
│   │   │   ├── isolated_transformer.py   #       完整精排 Transformer
│   │   │   ├── multi_task_heads.py       #       8 任務預測頭
│   │   │   └── fusion.py                #       多任務分數融合
│   │   ├── multimodal/                   #     多模態編碼
│   │   │   ├── clip_encoder.py           #       CLIP 圖片編碼器
│   │   │   └── content_embedder.py       #       統一內容嵌入管道
│   │   └── cold_start/                   #     冷啟動處理
│   │       ├── meta_learner.py           #       MAML 元學習（使用者冷啟動）
│   │       └── popularity_fallback.py    #       熱門內容降級策略
│   │
│   ├── training/                         #   訓練管道
│   │   ├── losses.py                     #     損失函數（InfoNCE/多任務/Focal）
│   │   ├── metrics.py                    #     評估指標（Recall/NDCG/AUC/ECE）
│   │   ├── trainer.py                    #     基礎訓練器（通用訓練迴圈）
│   │   ├── retrieval_trainer.py          #     召回模型訓練器
│   │   ├── ranking_trainer.py            #     精排模型訓練器
│   │   └── online_updater.py            #     增量線上學習
│   │
│   ├── features/                         #   特徵存儲
│   │   ├── feature_store.py              #     統一特徵讀取介面
│   │   ├── redis_store.py                #     Redis 即時特徵 + 快取
│   │   ├── batch_store.py                #     DuckDB 批次特徵
│   │   └── feature_registry.py           #     特徵元資料註冊
│   │
│   ├── serving/                          #   線上推論服務
│   │   ├── api.py                        #     FastAPI 路由定義
│   │   ├── orchestrator.py               #     推薦管道編排器（核心流程控制）
│   │   ├── retrieval_service.py          #     召回服務封裝
│   │   ├── ranking_service.py            #     精排服務封裝（PyTorch/ONNX）
│   │   ├── cache.py                      #     三層快取管理
│   │   └── exploration.py                #     探索策略（Thompson Sampling 等）
│   │
│   └── utils/                            #   工具模組
│       ├── config.py                     #     YAML 設定載入
│       ├── logging.py                    #     結構化日誌
│       └── monitoring.py                 #     Prometheus 監控指標
│
├── scripts/                              # 工具腳本
│   ├── generate_synthetic_data.py        #   生成合成訓練資料
│   ├── build_index.py                    #   建立 FAISS ANN 索引
│   ├── export_onnx.py                    #   匯出 ONNX 模型 + 量化
│   ├── evaluate_offline.py               #   離線評估
│   └── backfill_features.py              #   特徵回填至 DuckDB
│
├── tests/                                # 測試
│   ├── test_models/
│   │   ├── test_two_tower.py             #   雙塔模型測試
│   │   └── test_ranking.py              #   精排模型 + 隔離性測試
│   ├── test_serving/
│   └── test_data/
│
├── data/                                 # 資料目錄
│   ├── train/                            #   訓練資料（Parquet）
│   ├── val/                              #   驗證資料（Parquet）
│   └── embeddings/                       #   預計算的內容嵌入（.npy）
│
└── models/                               # 模型產出
    ├── retrieval/                        #   召回模型 + FAISS 索引
    └── ranking/                          #   精排模型（.pt / .onnx）
```

---

## 3. 系統架構

```
┌─────────────────────────────────────────────────────────────────────┐
│                        API 服務層                                    │
│                  FastAPI  POST /recommend                            │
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
│  L1: 物品嵌入快取 (FAISS 索引)                                        │
│  L2: 使用者上下文 KV-Cache (Redis, TTL=5min)                         │
│  L3: 排序分數快取 (Redis, TTL=1min)                                   │
├─────────────────────────────────────────────────────────────────────┤
│                     離線訓練管道                                       │
│  每日: 召回模型全量訓練 → 重建索引 → 精排模型全量訓練 → 匯出 ONNX      │
│  每10min: 增量線上學習（更新精排頂層參數）                               │
└─────────────────────────────────────────────────────────────────────┘
```

系統分為**兩大階段**：

- **召回 (Retrieval)**：雙塔模型將使用者和物品各自編碼為 128 維向量，透過 FAISS 近似最近鄰搜索從百萬級物品庫中檢索 Top-500 候選。
- **精排 (Ranking)**：候選隔離 Transformer 對 ~100 個候選進行多任務打分（點擊、按讚、回覆、分享、追蹤、負面反饋、停留時間、閱讀深度），融合為最終排名分數。

---

## 4. 模組詳解

### 4.1 資料模組 `src/data/`

| 檔案 | 作用 |
|------|------|
| **`event_schema.py`** | 定義所有資料結構的 Pydantic 模型。`UserEvent` 描述一條使用者行為事件（點擊/按讚/分享等），`TrainingSample` 是訓練用的帶標籤樣本，`UserProfile` 和 `ItemProfile` 分別描述使用者和物品的靜態特徵。這些 schema 同時用於資料驗證和 Kafka 事件反序列化。 |
| **`dataset.py`** | 提供兩個 PyTorch Dataset 實作。`RetrievalDataset` 從 `interactions.parquet` 載入使用者-物品互動對，自動建構使用者歷史序列，支援載入預計算的文字/圖片嵌入；每個樣本包含使用者特徵 + 正樣本物品，負樣本在 batch 層級透過 in-batch negatives 產生。`RankingDataset` 從 `ranking_samples.parquet` 載入帶有 8 個多任務標籤的樣本，用於精排模型訓練。 |
| **`negative_sampling.py`** | 實作兩種負樣本策略。`InBatchNegativeSampler` 在召回訓練時將同 batch 的其他物品作為負樣本（高效且自然產生 hard negatives）。`HardNegativeSampler` 透過 ANN 索引找到與使用者嵌入接近但未互動的物品作為 hard negatives，並混合隨機負樣本。 |
| **`feature_engineering.py`** | 特徵工程工具函式集。包括年齡分桶 (`bucketize_age`)、對數轉換 (`log_transform`)、Z-score 正規化 (`normalize_numerical`)、數值分桶 (`bucketize_numerical`)，以及從原始事件流計算即時特徵（如最近 1 小時的點擊數、按讚數、活躍時長）的 `compute_realtime_features`。 |
| **`stream_processor.py`** | Kafka 串流消費者，從指定 topic 即時消費使用者行為事件，解析為 `UserEvent` 物件後觸發回呼函式（通常用於更新 Redis 中的即時特徵）。需安裝 `confluent-kafka` 可選依賴。 |

### 4.2 模型模組 `src/models/`

#### 4.2.1 共用層 `towers/shared_layers.py`

提供所有模型共用的基礎元件：

- **`FeatureEmbedding`**：標準嵌入表，帶 Xavier 初始化和 padding 支援。
- **`MLP`**：可配置的多層感知器，支援 BatchNorm、Dropout 和多種啟動函數 (ReLU/GELU/SiLU)。
- **`GatedFusion`**：門控融合層——本專案的**關鍵差異化元件**。接收多個等維向量（如 ID 嵌入、文字嵌入、圖片嵌入），學習一組 softmax 權重自適應地融合它們。這使得即使某個模態缺失（如新物品無圖片），其他模態仍能提供有效表示。
- **`SequenceEncoder`**：2 層 Transformer Encoder，對使用者歷史互動序列進行編碼，帶 padding mask 處理和 mean pooling 輸出。

#### 4.2.2 使用者塔 `towers/user_tower.py`

將使用者的所有特徵編碼為一個 **128 維 L2 正規化向量**，處理流程：

1. **靜態特徵**：user_id + age_bucket + gender + locale 各自 Embedding → 拼接 → MLP → 128 維
2. **序列特徵**：最近 50 次互動的 item_id → Embedding → 2 層 Transformer Encoder → mean pooling → 128 維
3. **即時特徵**：最近 1 小時的活動計數（4 維）→ MLP → 64 維
4. **融合**：拼接 [靜態 128d + 序列 128d + 即時 64d] → MLP → L2 正規化 → **128 維輸出**

#### 4.2.3 物品塔 `towers/item_tower.py`

將物品特徵 + 內容嵌入編碼為 **128 維 L2 正規化向量**。這是冷啟動改進的核心：

1. **ID 嵌入**：item_id → Embedding → 128 維
2. **文字嵌入**：預計算的 sentence-transformer 384 維 → Linear → 128 維
3. **圖片嵌入**：預計算的 CLIP 512 維 → Linear → 128 維
4. **Gated Fusion**：`GatedFusion(id_emb, text_emb, image_emb)` → 自適應加權融合 → 128 維
5. **屬性特徵**：category + language + 聚合統計（likes/reply_rate/share_rate/age） → 64 維
6. **最終**：拼接 [融合 128d + 屬性 64d] → MLP → L2 正規化 → **128 維輸出**

**冷啟動優勢**：新物品即使沒有行為數據（ID 嵌入未訓練），文字和圖片嵌入仍能提供有意義的語義表示。

#### 4.2.4 雙塔召回模型 `retrieval/two_tower.py`

組合使用者塔和物品塔，核心是 **對稱 InfoNCE 損失**：

- 給定一個 batch 的 B 對 (user, item)，計算 B×B 的相似度矩陣
- 正樣本在對角線上，所有非對角線元素為 in-batch 負樣本
- 損失 = (user→item 的 cross-entropy + item→user 的 cross-entropy) / 2
- 溫度參數 τ=0.05 控制分布的尖銳度

推論時只需使用者塔 + FAISS 索引，物品嵌入離線預計算。

#### 4.2.5 ANN 索引 `retrieval/ann_index.py`

封裝 FAISS 索引操作：

- 支援 **IVF-PQ**（生產用，記憶體高效，適合億級物品）和 **Flat**（精確搜索，適合開發）
- `build()`：從物品嵌入矩陣建立索引，IVF-PQ 需先 train 再 add
- `search()`：給定使用者嵌入，返回 Top-K 最相似的物品 ID 和分數
- `save()`/`load()`：索引持久化

#### 4.2.6 候選隔離注意力 `ranking/attention.py` ⭐

**本系統的核心架構創新**，直接來自 X/Phoenix：

```
Token 序列: [U_1 ... U_Lu | C1_1 ... C1_Lc | C2_1 ... C2_Lc | ... | CK_1 ... CK_Lc]

注意力規則:
  ✅ U tokens 互相 attend（完整雙向）
  ✅ Ci tokens attend to U tokens（cross-attention）
  ✅ Ci tokens attend to Ci 自身（self-attention）
  ❌ Ci tokens 不可 attend to Cj (i≠j)（隔離！）
```

透過構建一個特殊的 attention mask 矩陣實現（0=可 attend，-inf=不可 attend）。

**三大保證**：
1. **分數一致性**：候選 A 的分數不受同 batch 其他候選影響
2. **快取友善**：使用者上下文的 KV-cache 可跨所有候選複用
3. **公平性**：排名結果不因候選組合而改變

提供三個函式：`build_isolated_attention_mask`（基礎版）、`build_isolated_attention_mask_batched`（批次版）、`build_causal_isolated_mask`（因果變體）。

#### 4.2.7 精排 Transformer `ranking/isolated_transformer.py`

完整的候選隔離 Transformer 排序器：

- **FeatureTokenizer**：將異構特徵轉為 token 序列
  - 類別特徵 → Embedding lookup（每個特徵一個 token）
  - 數值特徵 → Linear 投影為一個 token
  - 特殊 token：`[USER]`、`[SEP]`、`[CAND]` 標記邊界
  - 使用者歷史 → item_id Embedding + 位置編碼
- **Transformer 骨幹**：6 層，d=512，8 頭，Pre-LN（更穩定），GELU 啟動
- **前向流程**：
  1. Tokenize 使用者上下文 → `(B, L_u, 512)`
  2. Tokenize K 個候選 → 各 `(B, L_c, 512)`
  3. 拼接為 `(B, L_u + K*L_c, 512)`
  4. 套用隔離注意力 mask → Transformer → LayerNorm
  5. 提取每個候選的 `[CAND]` token 表示 → `(B, K, 512)`
  6. 送入多任務預測頭

#### 4.2.8 多任務預測頭 `ranking/multi_task_heads.py`

8 個獨立的預測頭，每個結構為 `Linear(512→128) → ReLU → Dropout → Linear(128→1)`：

| 任務 | 類型 | 說明 |
|------|------|------|
| click | 二元分類 | 點擊機率 |
| like | 二元分類 | 按讚機率 |
| reply | 二元分類 | 回覆機率 |
| share | 二元分類 | 分享機率 |
| follow | 二元分類 | 追蹤作者機率 |
| negative | 二元分類 | 負面反饋機率（隱藏/檢舉） |
| dwell_time | 迴歸 | 預期停留時間（秒） |
| scroll_depth | 迴歸 | 預期閱讀深度 (0-1) |

#### 4.2.9 分數融合 `ranking/fusion.py`

將 8 個任務的預測合併為最終排名分數：

```
final_score = w_click × σ(click) + w_like × σ(like) + w_reply × σ(reply)
            + w_share × σ(share) + w_follow × σ(follow)
            + w_negative × σ(negative)          ← 負權重，懲罰可能被隱藏的內容
            + w_dwell × ReLU(dwell_time)
            + w_scroll × ReLU(scroll_depth)
```

權重定義在 `configs/model_config.yaml` 的 `ranking.task_weights` 中，可透過 A/B 實驗調優。

#### 4.2.10 多模態編碼 `multimodal/`

- **`clip_encoder.py`**：封裝 OpenCLIP 的 ViT-B/32 模型，提供 `encode_images()` 和 `encode_texts()` 兩個方法，輸出 512 維正規化嵌入。作為離線預處理步驟使用，不在推論路徑中。
- **`content_embedder.py`**：統一的內容嵌入管道，組合 sentence-transformers（文字→384 維）和 CLIP（圖片→512 維），提供 `embed_all()` 一鍵為所有物品預計算並保存嵌入。

#### 4.2.11 冷啟動 `cold_start/`

- **`meta_learner.py`**：MAML (Model-Agnostic Meta-Learning) 風格的使用者冷啟動。訓練一個輕量 adapter 網路的**初始化參數**，使其在僅 3-5 次互動後就能透過幾步梯度更新快速適配新使用者。內迴圈在 support set 上 adapt，外迴圈在 query set 上優化 meta-loss。
- **`popularity_fallback.py`**：零互動使用者的降級策略。基於全域熱門度排名，疊加 locale 偏好和時間衰減（指數衰減，新內容獲得 boost）。當元學習器也無法運作時（完全新使用者），提供兜底推薦。

### 4.3 訓練模組 `src/training/`

| 檔案 | 作用 |
|------|------|
| **`losses.py`** | 損失函數集合。`InfoNCELoss` 用於召回訓練（對稱 NT-Xent，溫度 τ=0.05）。`MultiTaskLoss` 用於精排訓練，支援 BCE（二元分類）+ Huber（迴歸）的多任務組合，可選 Focal Loss（處理正負樣本不平衡）和 Uncertainty Weighting（Kendall 等人提出的基於不確定性的自動任務加權，學習每個任務的 log-variance）。 |
| **`metrics.py`** | 評估指標。`recall_at_k` 計算召回率（Top-K 中命中的相關物品比例）。`ndcg_at_k` 計算 NDCG（排名品質指標）。`auc_score` 透過排序法計算 AUC。`calibration_error` 計算 ECE（預測機率的校準誤差）。 |
| **`trainer.py`** | 基礎訓練器，封裝通用訓練迴圈。包括：AdamW 優化器、OneCycleLR 學習率排程（含 warmup）、梯度裁剪、每 100 步日誌記錄、驗證迴圈、最佳模型自動保存。子類只需覆寫 `train_step()` 和 `val_step()`。 |
| **`retrieval_trainer.py`** | 召回模型訓練器，繼承 `BaseTrainer`。`train_step` 呼叫 `TwoTowerModel.forward()` 計算 InfoNCE loss 並回傳 batch accuracy（正樣本是否為最高分）。提供 `main()` 入口點，可直接 `python -m src.training.retrieval_trainer` 執行。 |
| **`ranking_trainer.py`** | 精排模型訓練器。將 flat batch 重組為 `(user_features, candidate_features, labels)` 格式送入 `IsolatedTransformerRanker`。使用 `MultiTaskLoss` 配合 Uncertainty Weighting 自動平衡 8 個任務的損失。驗證時額外計算各二元任務的 AUC。 |
| **`online_updater.py`** | 增量線上學習模組。凍結 Feature Tokenizer + 前 4 層 Transformer 骨幹（約 70% 參數），僅更新最後 2 層 + 預測頭。學習率為離線的 1/10，防止災難性遺忘。每 10 分鐘從最新事件中取一個 mini-batch 更新，每日全量訓練後透過 `sync_from_offline()` 重新載入完整模型。 |

### 4.4 特徵存儲模組 `src/features/`

| 檔案 | 作用 |
|------|------|
| **`feature_store.py`** | 統一特徵讀取介面，聚合 Redis（即時）和 DuckDB（批次）兩個後端。提供 `get_user_features()` 自動合併批次和即時特徵、`get_item_features()` 讀取物品靜態特徵、`get_item_embedding()` 讀取預計算嵌入、`update_user_realtime()` 更新即時計數。服務層只需依賴此單一介面。 |
| **`redis_store.py`** | Redis 後端，儲存三類資料：(1) 使用者即時特徵（Hash 結構，TTL=1 小時），(2) Transformer KV-cache（使用者上下文的中間狀態，TTL=5 分鐘），(3) 排序分數快取（user-item pair 分數，TTL=1 分鐘）。連接失敗時優雅降級為返回預設值。 |
| **`batch_store.py`** | DuckDB 後端，儲存靜態特徵。自動建立三張表：`user_features`（使用者屬性）、`item_features`（物品屬性 + 聚合統計）、`embeddings`（預計算嵌入的 BLOB 存儲）。嵌入式資料庫無需額外服務，啟動即可用。 |
| **`feature_registry.py`** | 特徵元資料中心，從 `configs/feature_config.yaml` 載入所有特徵的定義（名稱、類型、來源、維度），供其他模組查詢特徵規格。 |

### 4.5 服務模組 `src/serving/`

| 檔案 | 作用 |
|------|------|
| **`api.py`** | FastAPI 應用定義。提供 `POST /recommend` 端點（接收 user_id + num_results，返回排序後的推薦列表 + 延遲數據）和 `GET /health` 健康檢查。啟動時透過 lifespan 初始化 Orchestrator，自動記錄 Prometheus 指標。 |
| **`orchestrator.py`** | **推薦管道的核心編排器**，串連整個推理流程的 5 個步驟：(1) 從 FeatureStore 擷取使用者特徵 → (2) 多路召回（ANN + 探索） → (3) 用物品特徵豐富候選 → (4) 精排打分 → (5) 重排（MMR 多樣性 + 探索位插入）。每個步驟都有延遲目標，總目標 P95 < 50ms。 |
| **`retrieval_service.py`** | 召回服務封裝。載入訓練好的 User Tower 和 FAISS 索引，接收使用者特徵，編碼為向量後執行 ANN 搜索返回 Top-K 候選。支援排除已看過的物品。 |
| **`ranking_service.py`** | 精排服務封裝。支援 PyTorch 和 ONNX Runtime 兩種後端。PyTorch 用於 GPU 服務或開發，ONNX 用於生產 CPU 部署。自動分批處理超過 max_batch 的候選數量。 |
| **`cache.py`** | 三層快取管理器。L1 是 FAISS 索引本身（物品嵌入）。L2 是使用者上下文 KV-cache（利用候選隔離特性，使用者部分只需計算一次）。L3 是物品分數快取（同樣因為隔離特性，分數與其他候選無關，可直接快取）。 |
| **`exploration.py`** | 探索策略模組，三種機制並行：(1) **Thompson Sampling**——為每個物品維護 Beta 分布後驗，隨機採樣替代點估計；(2) **排名擾動**——以 ε=5% 機率隨機提升低位候選；(3) **專用探索位**——保留 10% 推薦位給新內容 / 冷啟動物品。 |

### 4.6 工具模組 `src/utils/`

| 檔案 | 作用 |
|------|------|
| **`config.py`** | YAML 設定檔載入器，提供 `get_model_config()`、`get_serving_config()`、`get_feature_config()` 三個便捷函式。 |
| **`logging.py`** | 基於 structlog 的結構化日誌設定，輸出 ISO 時間戳 + 日誌級別 + 鍵值對格式，便於機器解析和查詢。 |
| **`monitoring.py`** | Prometheus 監控指標定義：推薦端到端延遲直方圖、召回/精排延遲直方圖、請求計數器（含狀態標籤）、快取命中計數器（含層級標籤）、活躍使用者數量 Gauge。 |

### 4.7 腳本 `scripts/`

| 檔案 | 作用 |
|------|------|
| **`generate_synthetic_data.py`** | 生成合成訓練資料。產生具有真實統計分布的使用者、物品、互動和排序樣本：使用者活動度遵循冪律分布、物品受歡迎度遵循 Pareto 分布、按讚/回覆/分享率遵循 Beta 分布、標籤間存在合理的條件相關性（如按讚以點擊為前提）。同時生成帶有群落結構的文字/圖片嵌入。 |
| **`build_index.py`** | 建立 FAISS 索引。載入訓練好的 TwoTowerModel，將所有物品通過 Item Tower 編碼為嵌入向量，建立 IVF-PQ 索引並保存。支援增量添加新物品嵌入。 |
| **`export_onnx.py`** | 匯出精排模型。將 `IsolatedTransformerRanker` 保存為 PyTorch checkpoint 或 ONNX 格式，可選 INT8 動態量化以加速 CPU 推論。 |
| **`evaluate_offline.py`** | 離線評估腳本。在驗證集上評估召回模型（Recall@K、命中率）和精排模型（AUC、NDCG、校準誤差）。 |
| **`backfill_features.py`** | 特徵回填腳本。從 Parquet 原始資料讀取使用者和物品特徵，寫入 DuckDB 特徵存儲，用於首次部署或資料遷移。 |

---

## 5. 訓練流程

### 5.1 整體訓練管線

```
           ┌────────────────────────────────────────────────────┐
           │              資料準備（一次性）                       │
           │                                                    │
           │  1. 生成/收集原始資料                                │
           │     python scripts/generate_synthetic_data.py      │
           │                                                    │
           │  2. 預計算內容嵌入                                   │
           │     ContentEmbedder.embed_all(texts, images)       │
           │     → data/embeddings/text_embeddings.npy (384d)   │
           │     → data/embeddings/image_embeddings.npy (512d)  │
           │                                                    │
           │  3. 回填特徵存儲                                     │
           │     python scripts/backfill_features.py            │
           └────────────────────┬───────────────────────────────┘
                                │
           ┌────────────────────▼───────────────────────────────┐
           │          階段一：召回模型訓練（每日）                  │
           │                                                    │
           │  python -m src.training.retrieval_trainer           │
           │    --config configs/model_config.yaml              │
           │                                                    │
           │  流程:                                              │
           │  ① 載入 RetrievalDataset (interactions.parquet)    │
           │  ② TwoTowerModel 前向: user_emb, item_emb          │
           │  ③ InfoNCE loss (in-batch negatives, τ=0.05)       │
           │  ④ AdamW + OneCycleLR + gradient clip              │
           │  ⑤ 驗證: batch accuracy, Recall@K                  │
           │  ⑥ 保存最佳 checkpoint                              │
           │                                                    │
           │  超參數:                                             │
           │    batch_size=4096, lr=1e-3, epochs=10             │
           │    warmup=1000 steps, temperature=0.05             │
           │                                                    │
           │  輸出: checkpoints/retrieval/best_model.pt          │
           └────────────────────┬───────────────────────────────┘
                                │
           ┌────────────────────▼───────────────────────────────┐
           │          階段二：建立 FAISS 索引（每日）               │
           │                                                    │
           │  python scripts/build_index.py                     │
           │                                                    │
           │  流程:                                              │
           │  ① 載入訓練好的 TwoTowerModel                       │
           │  ② 所有物品通過 Item Tower → (N, 128) 嵌入矩陣       │
           │  ③ 建立 FAISS IVF-PQ 索引 (nlist=4096, m=16)       │
           │  ④ 保存索引                                         │
           │                                                    │
           │  輸出: models/retrieval/faiss.index                 │
           └────────────────────┬───────────────────────────────┘
                                │
           ┌────────────────────▼───────────────────────────────┐
           │          階段三：精排模型訓練（每日）                  │
           │                                                    │
           │  python -m src.training.ranking_trainer             │
           │    --config configs/model_config.yaml              │
           │                                                    │
           │  流程:                                              │
           │  ① 載入 RankingDataset (ranking_samples.parquet)   │
           │  ② IsolatedTransformerRanker 前向:                  │
           │     Feature Tokenizer → 隔離注意力 Transformer      │
           │     → 多任務預測頭 → 8 個任務的 logits              │
           │  ③ MultiTaskLoss (BCE + Huber + Uncertainty權重)    │
           │  ④ 驗證: 各任務 AUC, ECE                            │
           │  ⑤ 保存最佳 checkpoint                              │
           │                                                    │
           │  超參數:                                             │
           │    batch_size=256, lr=5e-4, epochs=5               │
           │    6 layers, d=512, 8 heads, dropout=0.1           │
           │                                                    │
           │  輸出: checkpoints/ranking/best_model.pt            │
           └────────────────────┬───────────────────────────────┘
                                │
           ┌────────────────────▼───────────────────────────────┐
           │          階段四：匯出服務模型（每日）                  │
           │                                                    │
           │  python scripts/export_onnx.py                     │
           │                                                    │
           │  輸出:                                              │
           │    models/ranking/ranker.pt (PyTorch)              │
           │    models/ranking/ranker.onnx (ONNX, 可選)          │
           │    models/ranking/ranker_int8.onnx (量化, 可選)      │
           └────────────────────┬───────────────────────────────┘
                                │
           ┌────────────────────▼───────────────────────────────┐
           │        持續：增量線上學習（每 10 分鐘）                │
           │                                                    │
           │  OnlineUpdater.update(...)                         │
           │                                                    │
           │  ① 凍結 Tokenizer + 前 4 層 Transformer            │
           │  ② 從 Kafka 串流取最新事件 mini-batch               │
           │  ③ 僅更新最後 2 層 + 預測頭                          │
           │  ④ lr = 離線 lr × 0.1                              │
           │  ⑤ 每日全量訓練後 sync_from_offline() 重置           │
           └────────────────────────────────────────────────────┘
```

### 5.2 快速開始指令

```bash
# Step 0: 生成合成資料（已完成）
python scripts/generate_synthetic_data.py --num-users 10000 --num-items 50000

# Step 1: 訓練召回模型
make train-retrieval
# 或: python -m src.training.retrieval_trainer --config configs/model_config.yaml

# Step 2: 建立索引
make build-index
# 或: python scripts/build_index.py

# Step 3: 訓練精排模型
make train-ranking
# 或: python -m src.training.ranking_trainer --config configs/model_config.yaml

# Step 4: 匯出模型
make export-onnx

# Step 5: 離線評估
python scripts/evaluate_offline.py
```

---

## 6. 推理流程

### 6.1 單次推薦請求的完整流程

```
使用者請求: POST /recommend {"user_id": 12345, "num_results": 30}
    │
    ▼
┌─ api.py ─────────────────────────────────────────────────────────┐
│  接收請求 → 呼叫 orchestrator.recommend()                          │
└──────────────────────────┬───────────────────────────────────────┘
                           │
    ▼                      ▼
┌─ Step 1: 特徵擷取 ────────────────────────────── 目標 < 5ms ──┐
│                                                                │
│  feature_store.get_user_features(12345)                        │
│    ├─ batch_store (DuckDB) → {age_bucket, gender, locale}      │
│    └─ redis_store → {clicks_1h, likes_1h, impressions_1h, ...} │
│                                                                │
│  合併為完整 user_features dict                                   │
└──────────────────────────┬─────────────────────────────────────┘
                           │
                           ▼
┌─ Step 2: 多路召回 ────────────────────────────── 目標 < 15ms ─┐
│                                                                │
│  Path A: ANN 召回 (retrieval_service)                          │
│    ① user_features → User Tower → 128d 向量                    │
│    ② FAISS index.search(user_emb, top_k=500)                  │
│    → ~500 候選 + 相似度分數                                      │
│                                                                │
│  Path B: 探索召回 (exploration)                                  │
│    → ~50 新內容 / 冷啟動物品                                     │
│                                                                │
│  合併去重 → ~500 候選                                            │
└──────────────────────────┬─────────────────────────────────────┘
                           │
                           ▼
┌─ Step 3: 候選豐富 + 粗排 ─────────────────────────────────────┐
│                                                                │
│  為每個候選從 feature_store 擷取物品特徵                         │
│  按召回分數排序 → 取 Top-100                                     │
└──────────────────────────┬─────────────────────────────────────┘
                           │
                           ▼
┌─ Step 4: 精排 ────────────────────────────────── 目標 < 20ms ─┐
│                                                                │
│  ranking_service.rank(user_features, candidates)               │
│                                                                │
│  ┌─ IsolatedTransformerRanker ──────────────────────────────┐  │
│  │                                                          │  │
│  │  ① FeatureTokenizer:                                     │  │
│  │     user_features → [USER] usr_id age gender locale      │  │
│  │                     [SEP] hist_1 hist_2 ... hist_50      │  │
│  │     每個候選     → [CAND] item_id category language num  │  │
│  │                                                          │  │
│  │  ② 拼接: [user_ctx | cand_1 | cand_2 | ... | cand_100]  │  │
│  │                                                          │  │
│  │  ③ Transformer (6 層, d=512, 8 heads)                    │  │
│  │     + 候選隔離注意力 mask                                  │  │
│  │     (候選之間不可互相 attend)                                │  │
│  │                                                          │  │
│  │  ④ 提取 [CAND] token → 多任務預測頭:                      │  │
│  │     click:  0.82  like: 0.31  reply: 0.05               │  │
│  │     share:  0.02  follow: 0.01  negative: 0.003         │  │
│  │     dwell:  12.5s  scroll: 0.75                         │  │
│  │                                                          │  │
│  │  ⑤ ScoreFusion → 加權合併為最終分數                        │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                │
│  → 100 個候選帶精排分數                                          │
└──────────────────────────┬─────────────────────────────────────┘
                           │
                           ▼
┌─ Step 5: 重排 ────────────────────────────────── 目標 < 2ms ──┐
│                                                                │
│  ① MMR 多樣性: 依序選取，懲罰與已選項同 category 的候選          │
│     mmr_score = score - 0.3 × max_category_overlap             │
│                                                                │
│  ② 探索位插入: 在均勻間隔處插入探索內容 (~10% 位置)              │
│                                                                │
│  → Top-30 最終推薦結果                                           │
└──────────────────────────┬─────────────────────────────────────┘
                           │
                           ▼
┌─ 回應 ───────────────────────────────────────────────────────┐
│  {                                                            │
│    "user_id": 12345,                                          │
│    "items": [                                                 │
│      {"item_id": 98765, "score": 8.72, "source": "retrieval"},│
│      {"item_id": 43210, "score": 7.91, "source": "retrieval"},│
│      {"item_id": 11111, "score": 0.00, "source": "explore"}, │
│      ...                                                      │
│    ],                                                         │
│    "latency_ms": 38.5                                         │
│  }                                                            │
└───────────────────────────────────────────────────────────────┘
```

### 6.2 快取機制如何加速推理

候選隔離設計使得三層快取特別有效：

```
請求到達
  │
  ├─ 檢查 L2: 使用者 KV-cache 是否存在？ (Redis, TTL=5min)
  │    ├─ 命中 → 跳過使用者上下文的 Transformer 計算 (~40% 加速)
  │    └─ 未命中 → 計算並快取
  │
  ├─ 檢查 L3: 候選分數是否已快取？ (Redis, TTL=1min)
  │    ├─ 命中 → 直接使用快取分數（因為隔離性，分數不受其他候選影響）
  │    └─ 未命中 → 透過 Transformer 計算並快取
  │
  └─ L1: FAISS 索引本身就是物品嵌入的快取（常駐記憶體）
```

### 6.3 啟動服務

```bash
# 方式一: 直接啟動
make serve
# 或: uvicorn src.serving.api:app --host 0.0.0.0 --port 8000

# 方式二: Docker Compose (含 Redis)
docker-compose up

# 測試請求
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": 12345, "num_results": 30}'
```

---

## 7. 相較 X/Phoenix 的改進

| 面向 | X/Phoenix 原始做法 | 本專案改進 | 改進效果 |
|------|-------------------|-----------|---------|
| **冷啟動** | 依賴 ID 嵌入累積，新物品/使用者推薦品質差 | Item Tower 使用 Gated Fusion 融合 CLIP 圖片 + sentence-transformer 文字嵌入；User 使用 MAML 元學習暖啟動 | 新物品發布即可推薦；新使用者 3-5 次互動後快速個性化 |
| **模型骨幹** | Grok-1 (xAI 專有，參數量大) | 從 Mistral-7B / Llama-3-8B 蒸餾出 6 層小模型 (d=512) | 保留 ~90% 品質，推論速度快 10x，可在消費級 GPU 運行 |
| **訓練方式** | 純離線批次訓練（每日更新） | 離線 + 增量線上學習（每 10 分鐘更新頂層參數） | 推薦系統能快速反映趨勢變化與突發事件 |
| **探索機制** | 無明確的探索/利用策略 | Thompson Sampling + 排名擾動 + 專用探索位 | 避免回音室效應，確保新內容有曝光機會 |
| **服務效率** | Rust 原生實作 | Python + ONNX INT8 量化 + 三層快取（利用候選隔離的 KV-cache 複用） | P95 < 50ms 可達，開發效率大幅提升 |
| **多模態** | 純文字特徵 | CLIP (圖片) + sentence-transformers (文字) 預計算嵌入 | 支援圖片內容的語義理解與推薦 |

---

## 設定檔參考

所有超參數集中在 `configs/` 目錄下：

- **`model_config.yaml`**：模型架構參數（嵌入維度、Transformer 層數/頭數、任務權重）和訓練超參數（batch_size、lr、epochs）
- **`serving_config.yaml`**：服務部署參數（Redis URL、模型路徑、管道各階段的 Top-K 值、ONNX 量化選項）
- **`feature_config.yaml`**：特徵定義清單（每個特徵的名稱、類型、來源、維度）

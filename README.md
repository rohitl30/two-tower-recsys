# Two-Tower Neural Retrieval + Learning-to-Rank Recommender System

An end-to-end, production-style **two-stage recommendation system** built with **PyTorch**, **FAISS**, **LightGBM LambdaMART**, and **FastAPI**, benchmarked under a **strict zero-leakage chronological evaluation protocol** on **MovieLens-100K**.

![Python](https://img.shields.io/badge/Python-3.11%2B%20(verified%20on%203.14)-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20Two--Tower-ee4c2c)
![FAISS](https://img.shields.io/badge/Vector%20Index-FAISS%20FlatIP-005571)
![LightGBM](https://img.shields.io/badge/Reranker-LightGBM%20LambdaMART-2a9d8f)
![FastAPI](https://img.shields.io/badge/Serving-FastAPI-009688)

---

## Architecture Overview

Modern large-scale recommenders split retrieval and ranking to balance **sub-millisecond catalog scan speed** with **high-precision cross-feature ranking**.

```mermaid
flowchart LR
    subgraph Offline["Offline Training Pipeline"]
        D["MovieLens-100K<br/>(Chronological Split:<br/>Train / Val / Test)"] --> TT["PyTorch Two-Tower<br/>(In-Batch InfoNCE +<br/>False-Negative Masking +<br/>ID Dropout)"]
        TT --> E["L2-Normalized Embeddings<br/>(64-dim User & Item)"]
        E --> IDX["FAISS IndexFlatIP<br/>(Exact Inner Product)"]
        E --> LTR["LightGBM LambdaMART<br/>(18 Cross-Features on<br/>Val Candidate Slates)"]
    end

    subgraph Online["Online Serving (FastAPI)"]
        REQ["POST /recommend<br/>(user_id, top_k, stage)"] --> RET["Stage 1: FAISS Search<br/>Top-100 Candidates (~0.14 ms)"]
        IDX -.-> RET
        RET --> FEAT["Slate Feature Builder<br/>(z-score, rank, genre overlap,<br/>popularity, recency, ratings)"]
        FEAT --> RANK["Stage 2: LTR Reranker<br/>Top-K Re-scoring (~7.0 ms)"]
        LTR -.-> RANK
        RANK --> RESP["Ranked JSON +<br/>Latency Breakdown"]
    end
```

### Stage Highlights
- **Stage 1 — PyTorch Two-Tower Neural Retrieval (`src/recsys/models/two_tower.py`)**:
  - Dual MLP towers with `LayerNorm`, `SiLU`, `Dropout`, and L2-normalized 64-dim embeddings.
  - Combines learned ID embeddings (with an `<UNK>` slot + **15% item ID dropout** and **5% user ID dropout** during training for cold-start robustness) with dense metadata features (demographics, train-only activity/genre profile, movie genres, and release year).
  - Trained with **symmetric temperature-scaled in-batch InfoNCE loss** (`tau=0.07`) and **false-negative collision masking** when the same item appears twice in a batch.
  - Early stopping strictly on validation `Recall@20`.
- **Vector Index (`src/recsys/models/index.py`)**:
  - Wraps **FAISS (`faiss_flat_ip`, `faiss-cpu 1.16.1`)** with optional IVF support (`IndexIVFFlat`) and a transparent vectorized NumPy BLAS fallback when `faiss-cpu` is unavailable.
- **Stage 2 — Learning-to-Rank Reranker (`src/recsys/models/reranker.py`)**:
  - **LightGBM LambdaMART (`LGBMRanker`)** (with transparent `HistGradientBoostingClassifier` fallback) trained exclusively on validation targets and train-derived features (**test set is never touched**).
  - **18 engineered cross-features**: `tt_score`, `tt_rank`, `tt_rank_inv`, `tt_zscore`, `tt_gap_top1`, `tt_gap_mean`, `genre_dot`, `genre_cosine`, `item_pop_log`, `item_pop_share`, `item_mean_rating`, `item_recency`, `item_release_year`, `item_is_cold_start`, `user_hist_len_log`, `user_mean_rating`, `rating_diff`, and `pop_x_tt_score`.

---

## Dataset Provenance & Evaluation Protocol

All reported benchmark numbers below were produced from the real **MovieLens-100K** dataset (`https://files.grouplens.org/datasets/movielens/ml-100k.zip`, GroupLens Research).

| Property | Value |
| --- | --- |
| Dataset Used | **MovieLens-100K** (`is_fallback: false`) |
| Users / Catalog Items | `943` users / `1,682` items |
| Raw / Filtered Interactions | `100,000` / `100,000` (`positive_rating_threshold: 1`, implicit feedback) |
| Split Strategy | **Strict chronological leave-last-k-out per user** (`val_k=1`, `test_k=2`) |
| Train / Val / Test Interactions | `97,171` / `943` / `1,886` |
| Train Matrix Density | `6.126%` |
| Cold-Start Slice Definition | Items with `<= 15` train interactions (`683` items; `8` with `0` train interactions) |
| Cold-Start Test Slice | `168` test interactions across `144` users |
| Feature Dimensions | User: `45` dims / Item: `20` dims (all scalers & stats fit strictly on **train**) |
| Active Backends | Vector Index: `faiss_flat_ip` · Reranker: `lightgbm_lambdarank` |
| Seed / Device | `seed=42` / `cpu` |

> **Note:** `src/recsys/data.py` also includes a realistic, explicitly labeled **Synthetic E-Commerce Fallback** generator (user segments, categories, prices, Zipf popularity skew, seasonality, and cold-start launches) used only when MovieLens-100K cannot be downloaded. It was **not** used for the benchmark numbers below.

---

## What We Measured (KPIs & Goals)

The goal of this project is to build a **two-stage recommender system** that combines fast neural candidate retrieval with precision cross-feature ranking — improving **top-of-slate ranking quality, catalog coverage, and cold-start discovery** over classical baselines under a strict zero-leakage split.

| KPI | What It Measures | Why It Matters |
| --- | --- | --- |
| **NDCG@10 / MRR@10** | Position-weighted ranking quality & rank of the first relevant item | Measures whether users see their best matches right at the top |
| **Recall@10 / Recall@20 / HitRate@10** | Fraction of held-out future items recovered in top-K | Measures Stage-1/Stage-2 ability to avoid missing relevant items |
| **Catalog Coverage@10** | Share of catalog items recommended across all users | Guards against popularity collapse / filter bubbles |
| **ILD@10** | Intra-list genre/content dissimilarity within a recommendation slate | Measures slate variety for a single user |
| **Cold-Start Recall@20** | Recall on long-tail / new items (`<= 15` train interactions) | Critical for marketplaces with constant new item launches |
| **P50 / P95 Serving Latency (ms)** | Warm per-request recommendation time | Confirms real-time online serving feasibility |

---

## Benchmark Results (MovieLens-100K)

All four systems were evaluated on the exact same held-out test set (`943` users, excluding each user's train + val seen items) using `python -m recsys.evals`. Source of truth: [benchmark_results.json](results/benchmark_results.json) and [benchmark_summary.csv](results/benchmark_summary.csv).

| Model | Recall@10 | Recall@20 | NDCG@10 | HitRate@10 | MRR@10 | Coverage@10 | ILD@10 | Cold-Start R@20 | P50 Latency (ms) | P95 Latency (ms) | Train Time (s) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `popularity` | 0.0562 | 0.0912 | 0.0344 | 0.1092 | 0.0386 | 5.4% | **0.7445** | 0.0000 | **0.0145** | **0.0265** | 0.00 |
| `svd_cf` | **0.0965** | **0.1644** | 0.0542 | **0.1771** | 0.0550 | 38.2% | 0.7271 | 0.0069 | 0.1270 | 0.1633 | 0.14 |
| `two_tower_retrieval` (Stage 1) | 0.0589 | 0.1124 | 0.0315 | 0.1113 | 0.0313 | **88.5%** | 0.6521 | **0.1562** | 0.1421 | 0.3042 | 269.59 |
| `two_tower_plus_ltr` (Stage 1+2) | 0.0960 | 0.1569 | **0.0593** | 0.1707 | **0.0640** | 58.7% | 0.6567 | 0.0208 | 7.1615 | 8.5499 | 271.14 |

### Key Improvements & Takeaways
1. **Best Ranking Quality (`two_tower_plus_ltr`)**: Combining Two-Tower retrieval with LightGBM LambdaMART reranking achieves the highest **NDCG@10 (`0.0593`, +9.4% vs. SVD CF, +88.3% vs. Stage 1 alone)** and highest **MRR@10 (`0.0640`, +16.4% vs. SVD CF, +104.5% vs. Stage 1 alone)** while keeping `Recall@10` essentially tied with SVD CF (`0.0960` vs. `0.0965`).
2. **Massive Cold-Start & Coverage Advantage**: In-batch InfoNCE loss acts as an implicit popularity debiaser while item ID dropout forces metadata reliance. Stage-1 Two-Tower achieves **88.5% Catalog Coverage@10** (vs. `5.4%` Popularity and `38.2%` SVD CF) and **Cold-Start Recall@20 of `0.1562`** (**22.6x higher than SVD CF's `0.0069`**). After Stage-2 reranking, `two_tower_plus_ltr` still retains **58.7% coverage (+53.7% relative vs. SVD CF)** and **3.0x higher cold-start recall@20 than SVD CF**.
3. **Production Latency Profile**: Stage-1 FAISS retrieval executes in **0.14 ms P50 / 0.30 ms P95**. Reranking the top-100 slate with LightGBM adds ~7 ms (**7.16 ms P50 / 8.55 ms P95** end-to-end on CPU), fitting comfortably inside standard online serving SLAs.
4. **Why Scale Matters**: On this compact 1.6K-item catalog, SVD CF remains fast and competitive on raw `Recall@20` (`0.1644` vs. `0.1569`), highlighting why two-tower neural retrieval earns its biggest edge as **catalog size, cold-start churn, and side-information richness** scale up (see [Colab GPU Scaling Notebook](notebooks/colab_gpu_ml1m_scaling.ipynb)).

---

## Visual Analysis

### Two-Tower Training Convergence & Early Stopping
Train InfoNCE loss decreased smoothly from `5.3489` (epoch 1) to `4.9619` (epoch 27), with early stopping selecting **epoch 21** at peak validation `Recall@20 = 0.1421` (`269.6s` total CPU runtime).

![Training Curves](docs/assets/training_curves.png)

### Ranking Performance Across All 4 Models
Stage-2 LTR reranking elevates Two-Tower from baseline-level precision to #1 **NDCG@10** and #1 **MRR@10**.

![Model Comparison](docs/assets/model_comparison.png)

### Coverage, Diversity & Cold-Start Trade-off
Two-Tower uniquely dominates catalog breadth and cold-start retrieval; Stage-2 LTR trades a slice of tail exposure for sharp top-of-slate ranking accuracy.

![Coverage and Cold-Start Trade-off](docs/assets/diversity_coverage_tradeoff.png)

---

## Quickstart

### 1. Local Setup
```bash
git clone https://github.com/rohitl30/two-tower-recsys.git
cd two-tower-recsys

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[ann,ltr,dev]"
```

### 2. Run Full Training, Evaluation & Chart Generation
```bash
python -m recsys.evals
```
This downloads MovieLens-100K (into gitignored `data/raw/`), runs all 4 models, writes `results/benchmark_results.json` & `results/benchmark_summary.csv`, updates `docs/assets/*.png`, and saves the serving bundle to `artifacts/serving_bundle.joblib`.

### 3. Run Linting & Tests
```bash
ruff check src tests
pytest -v
```

### 4. Start the FastAPI Serving Layer
```bash
uvicorn recsys.api:app --host 0.0.0.0 --port 8000
# or via Docker:
docker build -t two-tower-recsys .
docker run -p 8000:8000 -v "$(pwd)/artifacts:/app/artifacts" two-tower-recsys
```

---

## API Examples

### Health Check
```bash
curl http://localhost:8000/health
```

### Personalized Two-Stage Recommendations
```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "top_k": 5, "stage": "reranked"}'
```

Response shape:
```json
{
  "user_id": 1,
  "stage": "reranked",
  "items": [
    {
      "item_id": 408,
      "title": "Close Shave, A (1995)",
      "score": -1.356743,
      "genres": ["Animation", "Comedy", "Thriller"],
      "rank": 1
    }
  ],
  "latency": {
    "retrieval_ms": 0.579,
    "rerank_ms": 38.446,
    "total_ms": 39.028
  },
  "backends": {
    "vector_index": "faiss_flat_ip",
    "reranker": "lightgbm_lambdarank"
  }
}
```
*(First-request cold latency shown; warm steady-state latency across 200 sampled users is **7.16 ms P50 / 8.55 ms P95**.)*
Pass `"stage": "two_tower"` to serve raw Stage-1 FAISS retrieval directly (`rerank_ms: 0.0`).

### Item-to-Item Similarity
```bash
curl "http://localhost:8000/similar-items/50?top_k=3"
```
Returns neighbors for *Star Wars (1977)*: `181` (*Return of the Jedi (1983)*), `222` (*Star Trek: First Contact (1996)*), and `1` (*Toy Story (1995)*).

---

## Scaling to MovieLens-1M / 20M (Colab GPU)

See [notebooks/colab_gpu_ml1m_scaling.ipynb](notebooks/colab_gpu_ml1m_scaling.ipynb) for:
- Mixed precision training (`torch.amp.autocast` FP16/BF16) with large in-batch negative pools (`batch_size=1024+`)
- FAISS `IndexIVFPQ` recall-vs-latency sweep across `nprobe` settings vs exact `IndexFlatIP`
- Production migration checklist (hashed embeddings, managed vector DBs, impression-logged LambdaMART refresh)

---

## Project Structure

```text
two-tower-recsys/
├── configs/default.yaml                 # Reproducible experiment & model config
├── docs/assets/                         # Generated publication-quality charts
├── notebooks/
│   └── colab_gpu_ml1m_scaling.ipynb     # GPU AMP + FAISS IVF-PQ scaling notebook
├── results/
│   ├── benchmark_results.json           # Full metrics, history, metadata, timings
│   └── benchmark_summary.csv            # Compact model comparison table
├── src/recsys/
│   ├── api.py                           # FastAPI serving app & latency breakdown
│   ├── cli.py                           # CLI entrypoint (`benchmark`, `serve`)
│   ├── config.py                        # YAML loader & deterministic seeding
│   ├── data.py                          # MovieLens-100K + synthetic fallback + split
│   ├── evals.py                         # Full benchmark harness & chart plotting
│   ├── metrics.py                       # Recall, NDCG, HitRate, MRR, Coverage, ILD
│   └── models/
│       ├── baselines.py                 # Popularity & TruncatedSVD CF
│       ├── index.py                     # FAISS Flat/IVF + NumPy exact fallback
│       ├── reranker.py                  # LightGBM LambdaMART + HistGB fallback
│       └── two_tower.py                 # PyTorch Two-Tower + InfoNCE + early stop
├── tests/                               # 16 unit & integration tests (pytest)
├── .github/workflows/ci.yml             # GitHub Actions ruff + pytest workflow
├── Dockerfile                           # Slim CPU serving container
├── pyproject.toml                       # Package & tool config
└── requirements.txt                     # Frozen environment snapshot
```

---

## Engineering Decisions & Design Trade-offs

- **Why strict chronological splitting matters**: Random splits leak future user behavior and popularity trends into training. Leave-last-k-out per user sorted by `(timestamp, item_id)` with train-only scalers, Bayesian-smoothed ratings, and user genre profiles mirrors production serving.
- **How Two-Tower solves cold start**: Traditional collaborative filtering (SVD/ALS) assigns zero factors to unseen items (`0.0069` Cold-Start R@20 here). By combining ID embeddings with content metadata and applying **15% item ID dropout to `<UNK>`** during InfoNCE training, the item tower produces strong embeddings for brand-new items from metadata alone (`0.1562` Cold-Start R@20).
- **Why in-batch InfoNCE improves coverage + why false-negative masking matters**: Frequent items appear as negatives proportionally to their frequency, implicitly applying log-Q popularity debiasing (`88.5%` coverage). Masking off-diagonal batch collisions prevents treating a valid duplicate positive item as a negative label.
- **Why two stages beat a single model**: Stage 1 decouples user and item encoders so all item vectors can be precomputed offline and queried in sub-millisecond time (`0.14 ms`), at the cost of no early user-item cross-features. Stage 2 restores rich cross-features (`tt_zscore`, `genre_cosine`, `rating_diff`, recency, popularity) over just 100 candidates to maximize `NDCG@10` and `MRR@10` within ~7 ms.
- **Why LightGBM LambdaMART beats pointwise BCE for reranking**: LambdaMART optimizes listwise/pairwise NDCG-weighted gradients directly within each user's candidate slate rather than calibrating absolute click probabilities across heterogeneous users.

---

## Limitations & Scope for Improvement

Documenting current gaps clarifies how this system would evolve toward production scale:
- **Dataset scale & implicit feedback simplification (MovieLens-100K)**: Only `943` users / `1,682` items and ratings `>= 1` treated as positive implicit interactions (ignoring explicit rating strength and negative feedback like skips). *Next step:* Scale to **MovieLens-1M / 20M** (via the Colab GPU notebook) with graded relevance labels (`0–3`) for LambdaMART and log-Q correction.
- **No sequential or real-time session modeling**: The user tower encodes static demographics and aggregated train-only history rather than ordered interaction sequences. *Next step:* Add a SASRec/GRU4Rec/Transformer sequential encoder and real-time session-feature updates.
- **No rich multimodal / text item embeddings**: Item metadata uses one-hot genres and release year only. *Next step:* Fuse pretrained title/synopsis/image embeddings (e.g., sentence-transformers / CLIP) to boost cold-start Recall even further.
- **Offline metrics only (no online A/B testing or IPS debiasing)**: Offline MovieLens splits suffer from exposure/selection bias and cannot measure long-term retention or revenue impact. *Next step:* Add Inverse Propensity Scoring (IPS/SNIPS), calibration checks, and a simulated online interleaving / contextual-bandit exploration layer (e.g., ε-greedy/UCB) to prevent popularity bias in Stage 2.
- **Exact FAISS `IndexFlatIP` & single-process serving**: Great for 1.6K items, but million-item catalogs require approximate indexing and horizontal scaling. *Next step:* Benchmark `IndexIVFPQ` / HNSW recall-vs-latency sweeps, add Redis feature store caching, and set up automated drift monitoring & scheduled retraining.

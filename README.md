# HexRoute — Global Location-Agnostic Safe Routing Engine

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Valhalla](https://img.shields.io/badge/Valhalla-Graph%20Engine-1E88E5)](https://github.com/valhalla/valhalla)
[![PostGIS + H3](https://img.shields.io/badge/PostGIS-Uber%20H3-336791?logo=postgresql&logoColor=white)](https://h3geo.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-Medallion%20DW-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)

[![Open ETL in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maykonlincolnusa/HexRoute/blob/main/notebooks/01_hexroute_etl_open_apis_dw.ipynb)
[![Open ML/DL Training in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maykonlincolnusa/HexRoute/blob/main/notebooks/02_hexroute_ml_dl_colab_training.ipynb)

**HexRoute** is a global, **location-agnostic** safe vehicle routing system designed to solve two critical failures of traditional GPS navigators:

1. **Routing through high-risk areas** — avoids dangerous shortcuts, structurally vulnerable streets (poor lighting, narrow/dead-end alleys, unpaved surfaces), and dynamic hazard zones.
2. **Wrong-way & invalid road routing** — detects directional conflicts in real GPS trajectories against OpenStreetMap (OSM) `oneway` tags, topological dead-end traps, and invalid car access metadata.

Instead of generating routes end-to-end with black-box neural networks (which lack topological guarantees), HexRoute pairs a deterministic graph routing engine (**Valhalla**) with **Machine Learning & Deep Learning models** (**LightGBM** + **PyTorch**) that dynamically rewrite edge costs indexed on **Uber H3**:

$$C(e, t) = \text{Time}(e, t) + \alpha \cdot \text{Risk}(e, t) + \beta \cdot \text{RoadError}(e)$$

---

## Key Experimental Results & Benchmarks

All metrics below were measured from **real multi-city open-data ingestion** (4 cities, 0 warnings) and **leak-free spatial cross-validation** (`GroupKFold` by H3 resolution-6 blocks) on Apple Silicon GPU (`mps`):

| Component | Key Metric | Measured Result |
| :--- | :--- | :--- |
| **Model A — Risk Prediction (`HexRiskNet`, PyTorch Residual MLP + MC Dropout)** | **ROC-AUC** (Spatial `GroupKFold`) | **`0.8555`** *(+13.4 pp over tree baseline)* |
| **Model A — Continuous Risk Calibration (`HexRiskNet`)** | **RMSE / MAE / Brier** | **`0.2380` / `0.1934` / `0.1697`** |
| **Model B — Wrong-Way Detector (`WrongWaySeqNet`, PyTorch 1D-CNN + BiGRU)** | **ROC-AUC / F1-Score** | **`0.9978` / `0.9484`** |
| **Model B — Wrong-Way Recall & Precision** | **Recall / Precision** | **`0.9902` / `0.9099`** |
| **Multi-City Open-Data ETL (4 Global Regions)** | **Gold Dataset Scale** | **`3,840` H3×hour rows · `1,064` real GPS sequences** |
| **Automated Test & Lint Suite** | **`pytest` / `ruff`** | **`23 passed` · `0 lint errors`** |

### 1. Real Multi-Region Data Extraction (6 Keyless Open APIs, 0 Warnings)

| Region | OSM Ways | H3 Cells (res-9) | Osmose QA Issues | OSM Notes | Public GPS Points | Real NYC Crashes | Gold Risk Rows (`H3 × 24h`) | GPS Wrong-Way Sequences |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`manhattan_midtown`** | 2,696 | 37 | 500 | 19 | 5,000 | **2,000** | 888 | 268 |
| **`sao_paulo_centro`** | 1,838 | 44 | 500 | 10 | 5,000 | — | 1,056 | 268 |
| **`lisboa_baixa`** | 2,918 | 35 | 500 | 85 | 5,000 | — | 840 | 314 |
| **`andorra_center`** | 1,210 | 44 | 421 | 25 | 5,000 | — | 1,056 | 214 |
| **Consolidated (`multi_region`)** | **8,662** | **160** | **1,921** | **139** | **20,000** | **2,000** | **3,840** | **1,064** *(169 positive)* |

### 2. Model A — Spatio-Temporal Risk Scoring (Leak-Free Spatial `GroupKFold`, H3 res-6)

Evaluated on the consolidated multi-region Gold Feature Store (`train_rows = 2,784`, `val_rows = 1,056`, hardware: Apple Silicon `mps`):

| Architecture | RMSE ↓ | MAE ↓ | ROC-AUC ↑ | Brier Score ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Tree Baseline (`HistGradientBoostingRegressor` local fallback; native LightGBM on Linux/Colab) | 0.2998 | 0.2351 | 0.7212 | 0.2151 |
| **PyTorch `HexRiskNet` (Residual MLP + `LayerNorm` + `SiLU` + MC Dropout)** | **0.2380** | **0.1934** | **0.8555** | **0.1697** |
| Hybrid Ensemble (`0.55 Tree + 0.45 HexRiskNet`) | 0.2568 | 0.2063 | 0.8037 | 0.1857 |

### 3. Model B — Wrong-Way & Invalid Road Detector (`WrongWaySeqNet`: 1D-CNN + BiGRU)

Trained on **1,064 real OSM GPS sequences** + 600 balanced sequence augmentations (`total = 1,664`, `val_rows = 333`, GPU `mps`):

| Metric | Score |
| :--- | :---: |
| **ROC-AUC** | **0.9978** |
| **F1-Score** | **0.9484** |
| **Precision** | **0.9099** |
| **Recall** | **0.9902** |

---

## System Architecture

```mermaid
flowchart LR
    subgraph OpenAPIs["6 Keyless Open APIs"]
        A1["Overpass OSM<br/>(Road Morphology)"]
        A2["Open-Meteo<br/>(Weather & 90m DEM)"]
        A3["Osmose QA v0.3<br/>(Topological Errors)"]
        A4["OSM Notes v0.6<br/>(Crowdsourced Reports)"]
        A5["OSM GPX v0.6<br/>(Public GPS Traces)"]
        A6["NYC Open Data<br/>(Real Collisions)"]
    end

    subgraph DW["ETL & Medallion Data Warehouse"]
        B["Bronze<br/>(Raw Parquet)"]
        S["Silver Star Schema<br/>(DuckDB: dim_h3_cell, dim_time_bucket, facts)"]
        G["Gold Feature Store<br/>(20 Leak-Free Features + GPS Sequences)"]
        BQ["BigQuery DDL & Parquet Exporter"]
        B --> S --> G --> BQ
    end

    subgraph ML["ML & Deep Learning Models"]
        MA1["Model A1: LightGBM / GBDT<br/>(Spatial H3 res-6 GroupKFold)"]
        MA2["Model A2: PyTorch HexRiskNet<br/>(Residual MLP + LayerNorm + MC Dropout)"]
        MB["Model B: PyTorch WrongWaySeqNet<br/>(1D-CNN + BiGRU + TopologyAuditor)"]
    end

    subgraph Serving["Serving & Routing Engine"]
        PG["PostGIS + H3<br/>(risk_hexagons, hard_blocks, wrong_way_flags)"]
        RD["Redis<br/>(Corridor & H3 Cache-Aside)"]
        API["FastAPI Async<br/>(POST /v1/route)"]
        VH["Valhalla Graph Engine<br/>(costing_options + exclude_polygons + exclude_locations)"]
        PG --> API
        RD --> API
        API <--> VH
    end

    OpenAPIs --> B
    G --> MA1
    G --> MA2
    G --> MB
    MA1 --> PG
    MA2 --> PG
    MB --> PG
```

---

## Keyless Open API Integrations

| Source | Extracted Signals | Role in HexRoute |
| :--- | :--- | :--- |
| **Overpass API (OSM)** | `highway`, `lanes`, `width`, `lit`, `maxspeed`, `surface`, `sidewalk`, `oneway`, `noexit`, node degrees, buildings | Location-agnostic road morphology (`X`) and topological auditing |
| **Open-Meteo Forecast & Elevation** | Hourly precipitation, visibility, wind speed, `is_day`, and 90m Copernicus DEM | Terrain slope proxy, temporal/weather context, and dynamic risk overlay |
| **Osmose QA API v0.3** | Routing defects, disconnections, and `oneway` graph conflicts | Independent external supervision (`y`) and Model B cross-validation |
| **OSM Notes API v0.6** | Multilingual reports (EN/PT/ES) for wrong-way, blocked roads, construction, hazards | Crowdsourced hazard target (`y`) and dynamic signal layer |
| **OSM Public GPS Trackpoints v0.6** | Anonymized public GPX traces (`lat`, `lon`, `heading`, `speed_kmh`) | Real directional mining for **Model B (`WrongWaySeqNet`)** |
| **NYC Open Data (Socrata `h9gi-nx95`)** | Real vehicle collisions (`crash_time`, injured/killed, coordinates) | Objective crash ground truth (`y`) with zero target leakage |

---

## Medallion Data Warehouse & Anti-Leakage Design

The data engineering pipeline in [`data_pipeline/`](data_pipeline/) follows a **Medallion Architecture** built on **DuckDB + Parquet** with cloud export to **Google BigQuery** ([`bigquery_exporter.py`](data_pipeline/warehouse/bigquery_exporter.py)):

- **Bronze (`data/warehouse/bronze/<region>/`)**: raw Parquet snapshots from each open API.
- **Silver (`data/warehouse/silver/<region>/` + `hexroute.duckdb`)**: **Star Schema** with dimensions (`dim_h3_cell`, `dim_time_bucket`) and fact tables (`fact_weather_hourly`, `fact_qa_issues`, `fact_crowd_notes`, `fact_gps_points`).
- **Gold (`data/warehouse/gold/<region>/`)**: consolidated Feature Store enriched with **H3 k-ring spatial neighborhoods (`h3.grid_disk(cell, 1)`)**, anti-leakage spatial blocks (`h3.cell_to_parent(cell, 6)`), and `(16, 6)` directional GPS sequence windows.

### Strict Anti-Leakage Separation (`X` vs `y`)
To ensure genuine spatial generalization across unseen cities, the **20 model input features (`RISK_FEATURE_COLUMNS`)** include **only** OSM road morphology, H3 k-ring structural neighbor averages, DEM terrain slope, cyclical time (`hour_sin`, `hour_cos`, `is_night`), and weather. External crash records (`open_crashes`), QA defects (`osmose_qa`), and crowd reports (`osm_notes`) are **strictly isolated in target `y`** and never leaked into `X`.

---

## Repository Structure

```text
HexRoute/
├── api/                 # Async FastAPI, SQLAlchemy 2.0 (PostGIS), Redis cache-aside, /v1/* routers
├── routing/             # Valhalla HTTPX client (/route, /trace_attributes), alpha/beta costing, H3 -> exclude_polygons
├── data_pipeline/       # 6 async open-API extractors, H3 k-ring aggregator, DuckDB Medallion DW, PostGIS sync, BigQuery
├── ml_risk/             # Model A: leak-free features, spatial GroupKFold, LightGBM + PyTorch HexRiskNet
├── ml_wrong_way/        # Model B: map-matching, TopologyAuditor, PyTorch WrongWaySeqNet (1D-CNN + BiGRU)
├── notebooks/           # Ready-to-run Google Colab GPU notebooks (ETL/DW and ML/DL Training)
├── infra/               # Dockerfile, PostGIS SQL schema (partitioned trajectories + GiST), Valhalla volume
├── tests/               # Pytest suite (23 unit & integration tests)
└── docker-compose.yml   # PostGIS + Redis + Valhalla + FastAPI API
```

---

## Quickstart

### 1. Run Full Stack via Docker Compose
```bash
cp .env.example .env
docker compose up --build -d
```

Check dependency health and request a safe route (`safe` | `balanced` | `fast`):
```bash
curl -s http://localhost:8000/health | jq

curl -X POST http://localhost:8000/v1/route \
  -H "Content-Type: application/json" \
  -d '{
    "origin": {"lat": 42.5063, "lon": 1.5218},
    "destination": {"lat": 42.5089, "lon": 1.5345},
    "departure_time": "2026-12-14T22:30:00Z",
    "profile": "safe"
  }'
```

Additional API endpoints:
- `POST /v1/telemetry/gps` — batch GPS ingestion into partitioned `gps_trajectories` indexed by H3 res-10.
- `POST /v1/constraints/hard-blocks` — register active hard-exclusion polygons (`GeoJSON Polygon`/`MultiPolygon`).
- `POST /v1/etl/trigger` — trigger the 6-API ETL + Medallion DW pipeline for any global bounding box.
- `GET /v1/models/status` — inspect trained model artifacts and evaluation metrics in `models/`.

### 2. Run ETL & Training Locally (`uv`)
```bash
uv sync --python 3.12 --extra all --group dev

# Run Open-API ETL for any bounding box worldwide
uv run --python 3.12 python -m data_pipeline.pipeline \
  --region sao_paulo_centro \
  --bbox="-46.648,-23.558,-46.630,-23.544"

# Train Model A (LightGBM / GBDT + PyTorch HexRiskNet) and Model B (WrongWaySeqNet)
uv run --python 3.12 python -m ml_risk.train \
  --gold-path data/warehouse/gold/multi_region/gold_risk_training_features.parquet \
  --output-dir models

uv run --python 3.12 python -m ml_wrong_way.train \
  --gold-path data/warehouse/gold/multi_region/gold_wrong_way_sequences.parquet \
  --output-dir models
```

### 3. Run GPU Training on Google Colab
1. [![Open ETL in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maykonlincolnusa/HexRoute/blob/main/notebooks/01_hexroute_etl_open_apis_dw.ipynb) [`notebooks/01_hexroute_etl_open_apis_dw.ipynb`](notebooks/01_hexroute_etl_open_apis_dw.ipynb) — extracts multi-city open data, builds the DuckDB Medallion Data Warehouse, and exports BigQuery DDL/Parquet.
2. [![Open ML/DL Training in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maykonlincolnusa/HexRoute/blob/main/notebooks/02_hexroute_ml_dl_colab_training.ipynb) [`notebooks/02_hexroute_ml_dl_colab_training.ipynb`](notebooks/02_hexroute_ml_dl_colab_training.ipynb) — trains native LightGBM + PyTorch `HexRiskNet` (with MC Dropout) + `WrongWaySeqNet` on Colab CUDA GPU (T4/L4/A100) and packages `hexroute_trained_models.zip`.

### 4. Automated Tests & Linting
```bash
uv run --python 3.12 pytest -q --tb=short
uv run --python 3.12 ruff check api routing ml_risk ml_wrong_way data_pipeline tests
```
*(23 unit and integration tests passing across costing profiles, H3/Valhalla spatial transforms, all 6 open-API parsers, DuckDB Medallion DW, BigQuery DDL export, Model A/B training & inference, and FastAPI endpoints.)*

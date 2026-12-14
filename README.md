<div align="center">

# HexRoute — Global Location-Agnostic Safe Routing Engine

**Hybrid Graph Routing (Valhalla) + Machine Learning (LightGBM) + Deep Learning (TensorFlow / Keras) + Spatial Indexing (PostGIS & Uber H3)**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![TensorFlow 2.22](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras 3](https://img.shields.io/badge/Keras-3.16-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![LightGBM 4.7](https://img.shields.io/badge/LightGBM-4.7-02569B?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![TensorBoard](https://img.shields.io/badge/TensorBoard-Reports-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/tensorboard)
[![PostGIS + H3](https://img.shields.io/badge/PostGIS-Uber%20H3-336791?style=for-the-badge&logo=postgresql&logoColor=white)](https://h3geo.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-Medallion%20DW-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org/)

<br/>

[![Open ETL in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maykonlincolnusa/HexRoute/blob/main/notebooks/01_hexroute_etl_open_apis_dw.ipynb)
[![Open ML/DL Training in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maykonlincolnusa/HexRoute/blob/main/notebooks/02_hexroute_ml_dl_colab_training.ipynb)

<br/>

[Key Results](#key-experimental-results--benchmarks) ·
[Cross-City Generalization](#leave-one-city-out-zero-shot-generalization) ·
[Why Hybrid ML/DL](#why-neural-networks-work-here--trade-offs--side-effects) ·
[Architecture](#system-architecture) ·
[Data Warehouse](#medallion-data-warehouse--anti-leakage-design) ·
[API & Quickstart](#quickstart)

</div>

---

**HexRoute** solves two critical safety & map-quality failures in traditional GPS routing engines anywhere in the world — **without relying on city-specific hardcoded rules or end-to-end neural path generation**:

1. **High-Risk Area Avoidance** — identifies structurally vulnerable streets (poor lighting, isolated corridors, narrow/dead-end alleys, unpaved segments) combined with dynamic weather, terrain, and crowdsourced hazard signals.
2. **Wrong-Way & Invalid Road Detection** — mines directional GPS trajectories `(lat, lon, heading, speed)` against OpenStreetMap (OSM) `oneway` tags and graph topology to flag reversed one-way streets, dead-end traps, and invalid car access paths.

Instead of predicting turn-by-turn geometry with a neural network, HexRoute keeps **Valhalla** as the deterministic graph solver and injects ML/DL risk & error probabilities into **dynamic edge costing** and **spatial exclusions** indexed on **Uber H3**:

$$C(e, t) = \text{Time}(e, t) + \alpha \cdot \text{Risk}(e, t) + \beta \cdot \text{RoadError}(e)$$

---

## Key Experimental Results & Benchmarks

All benchmarks below were measured end-to-end on **real multi-city open data** across **6 global cities on 3 continents** (0 extraction warnings), evaluated with strict **anti-leakage spatial `GroupKFold`** (H3 resolution-6 blocks) and **Leave-One-City-Out Zero-Shot validation** using **Native LightGBM 4.7.0** and **TensorFlow 2.22 / Keras 3.16**:

| Subsystem | Evaluation Protocol | Measured Performance |
| :--- | :--- | :--- |
| **Model A — Keras `HexRiskNet`** *(Residual MLP + MC Dropout)* | H3 res-6 Spatial `GroupKFold` (`n=1,224`) | **ROC-AUC `0.8498`** · **MAE `0.1613`** · **Brier `0.1511`** |
| **Model A — Hybrid Ensemble** *(`0.55 LightGBM + 0.45 Keras`)* | H3 res-6 Spatial `GroupKFold` (`n=1,224`) | **RMSE `0.2442`** *(beats both individual models)* · **ROC-AUC `0.8390`** |
| **Model A — Leave-One-City-Out** *(Unseen Global Cities)* | Zero-Shot on 6 held-out cities | **Up to `0.9653` ROC-AUC** (`Lisboa`) · **`0.8601` on real NYC crashes** (`Manhattan`) |
| **Model B — Keras `WrongWaySeqNet`** *(`Conv1D + BiGRU`)* | Held-out validation (`n=357`, `1,184` real GPS seqs) | **ROC-AUC `0.9979`** · **F1 `0.9688`** · **Precision `0.9688`** · **Recall `0.9688`** |
| **Global Open-Data ETL (6 Cities, 3 Continents)** | 6 Keyless APIs → Medallion Gold Store | **`12,016` OSM ways** · **`234` H3 cells** · **`5,616` rows** · **`4,000` real crashes** · **`30,000` GPS pts** |
| **Quality Assurance** | Automated `pytest` & `ruff` CI checks | **`23 passed`** · **`0 lint errors`** |

<br/>

![HexRoute Model A Benchmarks](docs/assets/model_a_benchmarks.png)

### 1. Model A — Spatial `GroupKFold` Benchmark (`train = 4,392` · `val = 1,224`)

| Architecture | RMSE ↓ | MAE ↓ | ROC-AUC ↑ | Brier Score ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **Native LightGBM 4.7** *(250 trees, leaf=31)* | 0.2619 | 0.1924 | 0.8147 | 0.1748 |
| **TensorFlow / Keras `HexRiskNet`** *(Residual MLP, 13 epochs)* | 0.2473 | **0.1613** | **0.8498** | **0.1511** |
| **Hybrid Ensemble** *(`0.55 LightGBM + 0.45 Keras`)* | **0.2442** | 0.1691 | 0.8390 | 0.1585 |

> **Top Location-Agnostic Risk Drivers (LightGBM Gain %):** `building_density` (**41.56%**), `intersection_degree` (**11.63%**), `has_lighting_ratio` (**7.40%**), `sidewalk_ratio` (**6.55%**), and H3 k-ring neighbor `nbr_avg_lighting_ratio` (**5.96%**).

---

### 2. Model B — Wrong-Way GPS Sequence Detector (`Conv1D + BiGRU`)

![HexRoute Model B Evaluation](docs/assets/model_b_wrong_way_eval.png)

Trained on **1,184 real OSM public GPS sequences** (with 194 empirical directional conflicts) plus 600 balanced sequence augmentations (`total = 1,784`, `val_rows = 357`, early-stopped at epoch 25):

| Metric | Score | Confusion Matrix (`n = 357`) |
| :--- | :---: | :--- |
| **ROC-AUC** | **0.9979** | **True Negatives (TN):** `258` |
| **F1-Score** | **0.9688** | **False Positives (FP):** `3` |
| **Precision** | **0.9688** | **False Negatives (FN):** `3` |
| **Recall** | **0.9688** | **True Positives (TP):** `93` |

---

### 3. Global 6-City Dataset & Leave-One-City-Out Zero-Shot Generalization

![HexRoute Global Dataset and Cross-City Generalization](docs/assets/global_dataset_overview.png)

#### Real Multi-Region Extraction Summary (6 Keyless Open APIs, 0 Warnings)

| Region | Continent | OSM Ways | H3 Cells (res-9) | Osmose QA | OSM Notes | GPS Points | Real NYC Crashes | Gold Rows (`H3×24h`) | Wrong-Way Seqs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`manhattan_midtown`** | North America | 2,696 | 37 | 500 | 19 | 5,000 | **2,000** | 888 | 268 |
| **`brooklyn_downtown`** | North America | 2,865 | 41 | 500 | 6 | 5,000 | **2,000** | 984 | 90 |
| **`sao_paulo_centro`** | South America | 1,838 | 44 | 500 | 10 | 5,000 | — | 1,056 | 268 |
| **`rio_copacabana`** | South America | 489 | 33 | 409 | 2 | 5,000 | — | 792 | 30 |
| **`lisboa_baixa`** | Europe | 2,918 | 35 | 500 | 85 | 5,000 | — | 840 | 314 |
| **`andorra_center`** | Europe | 1,210 | 44 | 421 | 25 | 5,000 | — | 1,056 | 214 |
| **Total (`multi_region`)** | **3 Continents** | **12,016** | **234** | **2,830** | **147** | **30,000** | **4,000** | **5,616** | **1,184** *(194 pos)* |

#### Leave-One-City-Out Zero-Shot Results (Trained on 5 Cities, Evaluated on Unseen 6th City)

| Held-Out Unseen City | Target Ground Truth (`y`) | Val Rows | LightGBM AUC | Keras `HexRiskNet` AUC | Hybrid Ensemble AUC | Ensemble RMSE ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`lisboa_baixa`** | `external_qa_crowd` | 840 | 0.9066 | 0.9508 | **0.9653** | **0.1711** |
| **`andorra_center`** | `external_qa_crowd` | 1,056 | 0.8680 | 0.9046 | **0.9239** | 0.2446 |
| **`rio_copacabana`** | `external_qa_crowd` | 792 | **0.9474** | 0.8063 | 0.9194 | 0.2922 |
| **`manhattan_midtown`** | **`open_crashes` (NYC)** | 888 | **0.8601** | 0.7331 | 0.8430 | 0.3644 |
| **`sao_paulo_centro`** | `external_qa_crowd` | 1,056 | 0.7903 | **0.8647** | 0.8381 | 0.2390 |
| **`brooklyn_downtown`** | **`open_crashes` (NYC)** | 984 | **0.7323** | 0.6329 | 0.7087 | 0.3441 |

> [!TIP]
> **Why the Hybrid LightGBM + Keras Ensemble Matters:** Notice the complementary generalization across continents — **Keras `HexRiskNet`** dominates on European & dense São Paulo grids (`Lisboa 0.9508`, `Andorra 0.9046`, `São Paulo 0.8647`), while **LightGBM** dominates on North American crash grids and coastal corridors (`Manhattan 0.8601`, `Brooklyn 0.7323`, `Rio 0.9474`). Combining them yields the lowest overall calibration error (**RMSE `0.2442`**) on Spatial `GroupKFold`.

---

## Why Neural Networks Work Here — Trade-offs & Side Effects

HexRoute intentionally decouples **path search** (deterministic graph algorithms) from **risk & map-error estimation** (ML/DL):

- **Where Neural Networks Excel:**
  - **Continuous Spatio-Temporal Risk (`HexRiskNet`):** Captures smooth non-linear interactions across 20 morphology, H3 k-ring neighbor, terrain, and cyclical time features (`0.8498` vs `0.8147` LightGBM ROC-AUC) and provides **MC Dropout epistemic uncertainty** (`predict_with_uncertainty`).
  - **Directional Sequence Mining (`WrongWaySeqNet`):** `Conv1D + Bidirectional GRU` learns variable-length vehicle trajectory patterns (`cos Δθ`, `sin Δθ`, speed, dead-end flags), separating single-driver wrong-way outliers from systemic OSM `oneway` tagging errors (`0.9979` ROC-AUC).
- **Where Neural Networks Would Fail:**
  - End-to-end neural route generation cannot strictly enforce turn restrictions, one-way legality, or `exclude_polygons`. Keeping **Valhalla** as the graph solver guarantees 100% topologically valid driving routes.
- **Side Effects & Engineering Mitigations:**
  - **Dependency Footprint & Cold Start:** TensorFlow adds ~500–700 MB and ~2–4s startup overhead. HexRoute isolates `tensorflow` and `tensorboard` in `[project.optional-dependencies].ml` so the live routing API (`POST /v1/route`) reads precomputed H3 scores from **PostGIS + Redis** with **zero** TensorFlow inference latency on the hot path.
  - **Spatial Overfitting Risk:** Mitigated via `Dropout`, `LayerNormalization`, `EarlyStopping`, `ReduceLROnPlateau`, and H3 resolution-6 **Spatial `GroupKFold`** so adjacent hexagons never leak across folds.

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

    subgraph ML["ML & Deep Learning + TensorBoard"]
        MA1["Model A1: LightGBM 4.7<br/>(Spatial H3 res-6 GroupKFold)"]
        MA2["Model A2: Keras HexRiskNet<br/>(Residual MLP + MC Dropout)"]
        MB["Model B: Keras WrongWaySeqNet<br/>(Conv1D + BiGRU + TopologyAuditor)"]
        TB["TensorBoard 2.22<br/>(Scalars, Histograms, Graphs, Text Reports)"]
        MA1 --> TB
        MA2 --> TB
        MB --> TB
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

| Source | Endpoint / Protocol | Extracted Signals | Role in HexRoute |
| :--- | :--- | :--- | :--- |
| **Overpass API (OSM)** | `overpass-api.de/api/interpreter` | `highway`, `lanes`, `width`, `lit`, `maxspeed`, `surface`, `sidewalk`, `oneway`, `noexit`, node degrees, buildings | Location-agnostic road morphology (`X`) & topology audit |
| **Open-Meteo Forecast & DEM** | `api.open-meteo.com/v1/{forecast,elevation}` | Hourly precipitation, visibility, wind, `is_day`, and 90m Copernicus DEM | Terrain slope proxy, temporal weather context, dynamic layer |
| **Osmose QA API v0.3** | `osmose.openstreetmap.fr/api/0.3/issues` | Routing defects, disconnections, and `oneway` graph conflicts | Independent external supervision (`y`) & Model B cross-check |
| **OSM Notes API v0.6** | `api.openstreetmap.org/api/0.6/notes.json` | Multilingual reports (EN/PT/ES) for wrong-way, closures, hazards | Crowdsourced hazard target (`y`) & dynamic signal layer |
| **OSM Public GPS Traces** | `api.openstreetmap.org/api/0.6/trackpoints` | Anonymized public GPX traces (`lat`, `lon`, `heading`, `speed_kmh`) | Real directional mining for **Model B (`WrongWaySeqNet`)** |
| **NYC Open Data (Socrata)** | `data.cityofnewyork.us/resource/h9gi-nx95.json` | Real vehicle collisions (`crash_time`, injured/killed, coordinates) | Objective crash ground truth (`y`) with zero target leakage |

---

## Medallion Data Warehouse & Anti-Leakage Design

The ETL & Data Warehouse layer in [`data_pipeline/`](data_pipeline/) follows a **Medallion Architecture** built on **DuckDB + Parquet** with cloud export to **Google BigQuery** ([`bigquery_exporter.py`](data_pipeline/warehouse/bigquery_exporter.py)):

- **Bronze (`data/warehouse/bronze/<region>/`):** raw Parquet snapshots from each open API.
- **Silver (`data/warehouse/silver/<region>/` + `hexroute.duckdb`):** **Star Schema** with dimensions (`dim_h3_cell`, `dim_time_bucket`) and fact tables (`fact_weather_hourly`, `fact_qa_issues`, `fact_crowd_notes`, `fact_gps_points`).
- **Gold (`data/warehouse/gold/<region>/`):** Feature Store enriched with **H3 k-ring spatial neighborhoods (`h3.grid_disk(cell, 1)`)**, anti-leakage spatial blocks (`h3.cell_to_parent(cell, 6)`), and `(16, 6)` directional GPS sequence windows.

> [!IMPORTANT]
> **Strict Anti-Leakage Separation (`X` vs `y`):** The **20 model input features (`RISK_FEATURE_COLUMNS`)** contain **only** OSM road morphology, H3 k-ring neighbor averages, DEM slope, cyclical time (`hour_sin`, `hour_cos`, `is_night`), and weather. External crash records (`open_crashes`), QA issues (`osmose_qa`), and crowd notes (`osm_notes`) are **strictly isolated in target `y`** and never leaked into `X`.

---

## TensorBoard Interactive Reporting

Both Model A and Model B log training/validation scalars, weight histograms, Keras computation graphs, and Markdown executive reports (in TensorBoard's **TEXT** tab):

```bash
# Launch TensorBoard locally
uv run --python 3.12 tensorboard --logdir logs/tensorboard
```

Inside Google Colab (`notebooks/02_hexroute_ml_dl_colab_training.ipynb`):
```python
%load_ext tensorboard
%tensorboard --logdir logs/tensorboard
```

---

## Repository Structure

```text
HexRoute/
├── api/                 # Async FastAPI, SQLAlchemy 2.0 (PostGIS), Redis cache-aside, /v1/* routers
├── routing/             # Valhalla HTTPX client (/route, /trace_attributes), alpha/beta costing, H3 -> exclude_polygons
├── data_pipeline/       # 6 async open-API extractors, H3 k-ring aggregator, DuckDB Medallion DW, reports, BigQuery
├── ml_risk/             # Model A: leak-free features, spatial GroupKFold, LightGBM + Keras HexRiskNet + TensorBoard
├── ml_wrong_way/        # Model B: map-matching, TopologyAuditor, Keras WrongWaySeqNet (Conv1D + BiGRU) + TensorBoard
├── notebooks/           # Google Colab GPU notebooks (Multi-Region ETL/DW & TF/Keras/LightGBM/TensorBoard)
├── docs/assets/         # High-DPI benchmark & evaluation charts rendered from real runs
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

Request a safe route (`safe` | `balanced` | `fast`):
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

<details>
<summary><b>Sample <code>POST /v1/route</code> Response &amp; Additional API Endpoints</b></summary>

```json
{
  "distance_km": 1.42,
  "duration_seconds": 180.0,
  "geometry": {
    "type": "LineString",
    "coordinates": [[1.5218, 42.5063], [1.5280, 42.5075], [1.5345, 42.5089]]
  },
  "h3_cells": ["8939689a4d3ffff", "8939689a4dbffff"],
  "safety_summary": {
    "profile": "safe",
    "alpha": 3.0,
    "beta": 5.0,
    "time_bucket": 22,
    "composite_cost": 288.0,
    "avg_route_risk": 0.2,
    "max_route_risk": 0.2,
    "hard_blocks_applied": 1,
    "risk_hexagons_excluded": 1,
    "wrong_way_flags_avoided": 1,
    "degraded_mode": false,
    "warnings": []
  },
  "cache_hit": true
}
```

- `POST /v1/telemetry/gps` — batch GPS ingestion into partitioned `gps_trajectories` indexed by H3 res-10.
- `POST /v1/constraints/hard-blocks` — register active hard-exclusion polygons (`GeoJSON Polygon`/`MultiPolygon`).
- `POST /v1/etl/trigger` — trigger the 6-API ETL + Medallion DW pipeline for any global bounding box.
- `GET /v1/models/status` — inspect trained `.keras` / LightGBM artifacts and TensorBoard log availability.

</details>

### 2. Run ETL, Training, Charts & TensorBoard Locally (`uv`)
```bash
uv sync --python 3.12 --extra all --group dev

# 1. Run Open-API ETL for any bounding box worldwide
uv run --python 3.12 python -m data_pipeline.pipeline \
  --region sao_paulo_centro \
  --bbox="-46.648,-23.558,-46.630,-23.544"

# 2. Train Model A (LightGBM + Keras HexRiskNet + Cross-City Eval) and Model B (Keras WrongWaySeqNet)
uv run --python 3.12 python -m ml_risk.train \
  --gold-path data/warehouse/gold/multi_region/gold_risk_training_features.parquet \
  --output-dir models --tensorboard-dir logs/tensorboard

uv run --python 3.12 python -m ml_wrong_way.train \
  --gold-path data/warehouse/gold/multi_region/gold_wrong_way_sequences.parquet \
  --output-dir models --tensorboard-dir logs/tensorboard

# 3. Regenerate benchmark charts & launch TensorBoard
uv run --python 3.12 python -m data_pipeline.reports
uv run --python 3.12 tensorboard --logdir logs/tensorboard
```

### 3. Automated Tests & Linting
```bash
uv run --python 3.12 pytest -q --tb=short
uv run --python 3.12 ruff check api routing ml_risk ml_wrong_way data_pipeline tests
```
*(23 unit and integration tests passing across costing profiles, H3/Valhalla spatial transforms, all 6 open-API parsers, DuckDB Medallion DW, BigQuery DDL export, Keras/LightGBM/TensorBoard Model A & B training/inference, and FastAPI endpoints.)*

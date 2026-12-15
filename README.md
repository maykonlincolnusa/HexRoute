<div align="center">

# HexRoute — Pluggable Safe-Routing & Map-Integrity Component

**Drop-in AI Safety Guardrails (`hexroute_sdk` + FastAPI) for Ride-Hailing (Uber, 99, DiDi, Bolt, Lyft) & Navigation Platforms (Waze, Google Maps, OSRM, GraphHopper, Valhalla)**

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

[The Problem & Solution](#the-problem--explicit-measured-resolution) ·
[How Mobility Apps Plug In](#how-ride-hailing--navigation-platforms-plug-in) ·
[8-City Benchmarks](#8-city--4-continent-ml--deep-learning-benchmarks) ·
[Architecture](#system-architecture) ·
[Medallion Data Warehouse](#medallion-data-warehouse--anti-leakage-design) ·
[Quickstart](#quickstart)

</div>

---

## The Problem & Explicit Measured Resolution

Traditional GPS engines optimize almost exclusively for **minimum travel time** ($\min \sum \text{Time}(e)$). Across global ride-hailing fleets (**Uber, 99, DiDi, Bolt, Lyft**) and navigation apps (**Waze, Google Maps**), this creates three costly real-world failures:

1. **Nighttime High-Risk Shortcut Traps:** Fastest-path algorithms cut through unlit, isolated, narrow, or dead-end streets without understanding structural urban risk or time-of-day exposure.
2. **Wrong-Way & Stale Map Metadata:** Municipalities flip `oneway` directions overnight and OSM/commercial maps lag behind, sending drivers into reversed one-way streets, pedestrian corridors, or dead-end traps.
3. **Unsafe Pickup & Dropoff Pins:** Dispatch engines place rider pickup pins inside high-risk zones or wrong-way blocks, forcing drivers into dangerous U-turns or exposing riders at night.

### How HexRoute Solves It

Rather than replacing a deterministic graph engine with an unconstrained neural network, **HexRoute** operates as a **pluggable safety middleware (`hexroute_sdk` + FastAPI)** that scores every **Uber H3** hexagon globally using **LightGBM + TensorFlow/Keras**, mines fleet GPS traces for directional conflicts, and injects dynamic costs & hard exclusions back into any routing engine:

$$C(e, t) = \text{Time}(e, t) + \alpha \cdot \text{Risk}(e, t) + \beta \cdot \text{RoadError}(e)$$

![HexRoute Explicit Problem Resolution Before vs After](docs/assets/problem_resolution_before_after.png)

### Measured Before vs. After Impact (204 Urban Trips & 72 Unsafe Pickups Across 8 Global Cities)

| Failure Mode Evaluated (`time_bucket = 22:00`) | **Before** *(Standard Fastest-Time GPS)* | **After** *(With HexRoute Component)* | Measured Impact |
| :--- | :---: | :---: | :--- |
| **Trips hitting wrong-way / restricted-access traps** *(8 cities)* | `71.1%` | **`34.8%`** | **`-51.1%` relative reduction** |
| **Wrong-way / trap exposure in Manhattan Midtown** | `90.3%` | **`12.9%`** | **`-85.7%` relative reduction** |
| **Wrong-way / trap exposure in Berlin Mitte** | `75.0%` | **`19.4%`** | **`-74.1%` relative reduction** |
| **Wrong-way / trap exposure in Lisboa Baixa** | `84.6%` | **`26.9%`** | **`-68.2%` relative reduction** |
| **Wrong-way / trap exposure in Beijing Chaoyang** | `52.4%` | **`28.6%`** | **`-45.4%` relative reduction** |
| **Unsafe pickup pin risk (`snap_safe_pin`, `69/72` relocated)** | `85.4%` mean risk | **`34.8%` mean risk** | **`-50.6 pp` risk drop** *(mean walk `342 m`)* |
| **Featured Real Brooklyn Trip (NYC)** | `142.3s` · Trap: **`True`** · Peak Risk: `0.68` | `164.8s` (`+22.5s`) · Trap: **`False`** · Peak Risk: `0.56` | **Trap eliminated cleanly** |

---

## How Ride-Hailing & Navigation Platforms Plug In

HexRoute ships as an **installable Python SDK (`hexroute_sdk`)** and a **polyglot REST API (`/v1/guardrails/*`)** with domain-tuned presets (`uber_99_didi`, `bolt_freenow_eu`, `waze_gmaps_nav`, `autonomous_fleet`). Platforms integrate in **three patterns** without rewriting their core router:

| Platform / Ecosystem | Integration Mode | What HexRoute Delivers |
| :--- | :--- | :--- |
| **99, Uber, DiDi, Lyft** *(Ride-Hailing)* | **In-Process SDK (`audit_candidates` + `snap_safe_pin`)** or `POST /v1/guardrails/*` | Vetoes candidate routes crossing wrong-way/hard-block segments, re-ranks safest route #1, and snaps unsafe nighttime pickup pins `< 300 m` onto safer arterials |
| **Bolt, FreeNow, OSRM, GraphHopper** *(EU Mobility)* | **Native `custom_model` Adapter** (`GET /v1/guardrails/export/graphhopper`) | Emits GraphHopper/OSRM-compatible GeoJSON `areas` & `priority` rules (`multiply_by: 0.0 / 0.15`) updated from live H3 scores |
| **Waze / Municipal Traffic Feeds** | **Waze CIFS 2.0 Feed** (`GET /v1/guardrails/export/waze_cifs`) | Exports `WRONG_WAY_MAP_ERROR` hazards & `ROAD_CLOSED` incidents in Waze Common Incident Feed Specification JSON |
| **Google Maps / Routes API v2** | **Post-Audit + Modifiers** (`GET /v1/guardrails/export/google_routes`) | Pairs `routeModifiers` with `audit_candidates()` to rank Google alternative polylines by safety cost $C(e,t)$ and MC Dropout uncertainty |
| **Valhalla (Self-Hosted)** | **Direct Native Integration** (`POST /v1/route`) | Injects `costing_options.auto`, `exclude_polygons`, and `exclude_locations` with automatic `degraded_mode` fallback |

### Self-Healing Map Loop for Fleets (How Drivers Stop Entering Wrong-Way Streets)
1. **Fleet Probe Mining:** Driver GPS traces (`lat, lon, heading, speed`) flow into `POST /v1/telemetry/gps` (partitioned PostGIS + H3 res-10).
2. **U-Turn & Divergence Detection:** **Model B (`WrongWaySeqNet`, `Conv1D + BiGRU`)** recognizes both systemic opposite traffic flow and ride-hailing **U-turn rejection probes** (drivers slowing down and reversing 180° at newly changed one-way entrances) with **`0.9956` ROC-AUC**.
3. **Instant Guardrail Propagation:** Within minutes (without waiting weeks for manual map edits), the segment is flagged in `wrong_way_flags` and exported to Valhalla `exclude_locations`, GraphHopper `custom_model`, and Waze CIFS.

### 12-Line Python SDK Example (`hexroute_sdk`)

```python
from hexroute_sdk import CandidateRoute, HexRouteSafetyComponent, PlatformPreset

guard = HexRouteSafetyComponent.from_gold_parquet(
    "data/warehouse/gold/multi_region/gold_risk_training_features.parquet",
    models_dir="models",
)

# 1. Audit & re-rank candidate routes from any upstream router (Uber/99/DiDi/Google/OSRM)
audited = guard.audit_candidates([
    CandidateRoute(route_id="fast_shortcut", coordinates=[(-46.642, -23.553), (-46.638, -23.551)], duration_seconds=310, distance_km=1.4),
    CandidateRoute(route_id="safe_arterial", coordinates=[(-46.642, -23.553), (-46.635, -23.555)], duration_seconds=355, distance_km=1.7),
], time_bucket=22, preset=PlatformPreset.RIDE_HAILING)

# 2. Snap an unsafe nighttime pickup pin onto the safest adjacent H3 cell
pin = guard.snap_safe_pin(lat=-23.551, lon=-46.638, time_bucket=22, max_walk_m=280.0)
```

---

## 8-City / 4-Continent ML & Deep Learning Benchmarks

All models were trained on **real multi-city open data** across **8 cities on 4 continents** (**North America, South America, Europe, Asia**) using **Native LightGBM 4.7.0** and **TensorFlow 2.22 / Keras 3.16** with **TensorBoard 2.22** reporting:

![HexRoute Model A Benchmarks](docs/assets/model_a_benchmarks.png)

### 1. Model A — Spatio-Temporal Risk Scoring (H3 res-6 Spatial `GroupKFold`, `train = 6,360` · `val = 1,488`)

| Architecture | RMSE ↓ | MAE ↓ | ROC-AUC ↑ | Brier Score ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **Native LightGBM 4.7** *(250 trees, leaf=31)* | 0.2414 | 0.1729 | 0.8552 | 0.1541 |
| **TensorFlow / Keras `HexRiskNet`** *(Residual MLP + MC Dropout, 22 epochs)* | **0.2181** | **0.1526** | **0.9016** | **0.1217** |
| **Hybrid Ensemble** *(`0.55 LightGBM + 0.45 Keras HexRiskNet`)* | 0.2184 | 0.1528 | 0.8901 | 0.1338 |

> **Top Location-Agnostic Risk Drivers (LightGBM Gain %):** `building_density` (**39.69%**), `intersection_degree` (**9.26%**), H3 neighbor `nbr_avg_lighting_ratio` (**7.43%**), `sidewalk_ratio` (**6.22%**), `speed_limit_kmh` (**4.87%**), and `has_lighting_ratio` (**4.45%**).

### 2. Model B — Wrong-Way & U-Turn Sequence Detector (`WrongWaySeqNet`: `Conv1D + BiGRU`)

![HexRoute Model B Evaluation](docs/assets/model_b_wrong_way_eval.png)

Trained on **1,458 real OSM public GPS sequences** (250 empirical directional conflicts) plus 600 balanced fleet U-turn & probe augmentations (`total = 2,058`, `val_rows = 412`, 21 epochs):

| Metric | Score | Validation Confusion Matrix (`n = 412`) |
| :--- | :---: | :--- |
| **ROC-AUC** | **0.9956** | **True Negatives (TN):** `298` |
| **F1-Score** | **0.9589** | **False Positives (FP):** `4` |
| **Precision** | **0.9633** | **False Negatives (FN):** `5` |
| **Recall** | **0.9545** | **True Positives (TP):** `105` |

### 3. Global 8-City Dataset & Leave-One-City-Out Zero-Shot Generalization

![HexRoute Global Dataset and Cross-City Generalization](docs/assets/global_dataset_overview.png)

| Region (4 Continents) | OSM Ways | H3 Cells | Osmose QA | OSM Notes | GPS Points | Real Crashes | Gold Rows (`H3×24h`) | Wrong-Way Seqs | Unseen-City Ensemble AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`manhattan_midtown`** *(US)* | 2,696 | 37 | 500 | 19 | 5,000 | **2,000** | 888 | 268 | **`0.8196`** *(LGBM `0.8400`)* |
| **`brooklyn_downtown`** *(US)* | 2,865 | 41 | 500 | 6 | 5,000 | **2,000** | 984 | 90 | **`0.6798`** *(LGBM `0.7091`)* |
| **`sao_paulo_centro`** *(BR)* | 1,838 | 44 | 500 | 10 | 5,000 | — | 1,056 | 268 | **`0.8847`** *(Keras `0.9225`)* |
| **`rio_copacabana`** *(BR)* | 489 | 33 | 409 | 2 | 5,000 | — | 792 | 30 | **`0.9154`** *(LGBM `0.9528`)* |
| **`lisboa_baixa`** *(PT)* | 2,918 | 35 | 500 | 85 | 5,000 | — | 840 | 314 | **`0.9536`** *(Keras `0.9536`)* |
| **`andorra_center`** *(AD)* | 1,210 | 44 | 421 | 25 | 5,000 | — | 1,056 | 214 | **`0.9422`** *(LGBM `0.9274`)* |
| **`berlin_mitte`** *(DE)* | 3,589 | 37 | 500 | 36 | 5,000 | — | 888 | 186 | **`0.7045`** *(Keras `0.7090`)* |
| **`beijing_chaoyang`** *(CN)* | 386 | 56 | 156 | 9 | 5,000 | — | 1,344 | 88 | **`0.6968`** *(LGBM `0.7035`)* |
| **Consolidated Total** | **15,991** | **327** | **3,486** | **192** | **40,000** | **4,000** | **7,848** | **1,458** *(250 pos)* | **8-City Zero-Shot** |

---

## Why Neural Networks Work Here — Trade-offs & Side Effects

- **Where Neural Networks Excel:** `HexRiskNet` learns smooth continuous risk interactions (`0.9016` vs `0.8552` LightGBM ROC-AUC) and provides **MC Dropout epistemic uncertainty**, while `WrongWaySeqNet` (`Conv1D + BiGRU`) classifies variable-length GPS directional sequences (`0.9956` ROC-AUC).
- **Where Trees Complement Neural Networks:** In Leave-One-City-Out tests, **LightGBM** generalizes better on North American crash grids and coastal corridors (`Manhattan 0.8400`, `Rio 0.9528`), whereas **Keras** leads on European and dense Latin American grids (`Lisboa 0.9536`, `São Paulo 0.9225`, `Berlin 0.7090`).
- **Why We Never Use End-to-End Neural Route Generation:** Neural nets cannot enforce hard turn legality or `exclude_polygons`. Keeping **Valhalla** (or host routers like OSRM/GraphHopper/Google) as the graph solver guarantees 100% valid road paths.
- **Production Latency Isolation:** TensorFlow/TensorBoard (~500–700 MB) live strictly in the optional `[ml]` training extra; online routing (`POST /v1/route` & `POST /v1/guardrails/*`) uses precomputed PostGIS/Redis/Parquet H3 lookups with zero TensorFlow inference overhead on the hot path.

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

    subgraph Component["hexroute_sdk & FastAPI Component"]
        PG["PostGIS + H3 & Redis Cache-Aside"]
        API["FastAPI Component<br/>(/v1/route · /v1/guardrails/*)"]
        AD["Engine Adapters<br/>(Valhalla · GraphHopper · Waze CIFS · Google Routes)"]
        PG --> API --> AD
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

## Medallion Data Warehouse & Anti-Leakage Design

The ETL pipeline in [`data_pipeline/`](data_pipeline/) structures global open data into a **Medallion Architecture** on **DuckDB + Parquet** with cloud export to **Google BigQuery** ([`bigquery_exporter.py`](data_pipeline/warehouse/bigquery_exporter.py)):

- **Bronze (`data/warehouse/bronze/<region>/`):** Raw Parquet snapshots from all 6 keyless open APIs (Overpass OSM, Open-Meteo Weather & 90m DEM, Osmose QA v0.3, OSM Notes v0.6, OSM Public GPS Traces v0.6, NYC Open Data Motor Vehicle Collisions `h9gi-nx95`).
- **Silver (`data/warehouse/silver/<region>/` + `hexroute.duckdb`):** **Star Schema** (`dim_h3_cell`, `dim_time_bucket`, `fact_weather_hourly`, `fact_qa_issues`, `fact_crowd_notes`, `fact_gps_points`).
- **Gold (`data/warehouse/gold/<region>/`):** Feature Store enriched with **H3 k-ring spatial neighborhoods (`h3.grid_disk(cell, 1)`)**, anti-leakage spatial blocks (`h3.cell_to_parent(cell, 6)`), and `(16, 6)` directional GPS sequence windows.

> [!IMPORTANT]
> **Zero Target Leakage (`X` vs `y`):** All **20 input features (`RISK_FEATURE_COLUMNS`)** come strictly from OSM road morphology, H3 k-ring neighbor averages, DEM terrain slope, cyclical time, and weather. External crash records (`open_crashes`), QA issues (`osmose_qa`), and crowd hazards (`osm_notes`) are **isolated strictly in target `y`**.

---

## Repository Structure

```text
HexRoute/
├── hexroute_sdk/        # Installable Python component: HexRouteSafetyComponent, Presets, EngineAdapters, benchmark
├── api/                 # Async FastAPI (/v1/route, /v1/guardrails/*, /v1/telemetry/*), PostGIS ORM, Redis cache
├── routing/             # Valhalla HTTPX client (/route, /trace_attributes), alpha/beta costing, H3 -> exclude_polygons
├── data_pipeline/       # 6 async open-API extractors, H3 k-ring aggregator, DuckDB Medallion DW, charts, BigQuery
├── ml_risk/             # Model A: leak-free features, spatial GroupKFold, LightGBM + Keras HexRiskNet + TensorBoard
├── ml_wrong_way/        # Model B: map-matching, TopologyAuditor, Keras WrongWaySeqNet (Conv1D + BiGRU) + TensorBoard
├── notebooks/           # Google Colab GPU notebooks (8-City ETL/DW & TF/Keras/LightGBM/TensorBoard Training)
├── docs/assets/         # High-DPI benchmark & problem-resolution visual dashboards
├── infra/               # Dockerfile, PostGIS SQL schema (partitioned trajectories + GiST), Valhalla volume
├── tests/               # Pytest suite (unit, SDK component, and integration tests)
└── docker-compose.yml   # PostGIS + Redis + Valhalla + FastAPI API
```

---

## Quickstart

### 1. Install as a Python Component (`hexroute_sdk`)
```bash
pip install -e .
```

### 2. Run Full Stack via Docker Compose
```bash
cp .env.example .env
docker compose up --build -d
```

<details>
<summary><b>REST API Examples (<code>POST /v1/route</code>, <code>POST /v1/guardrails/audit-routes</code>, <code>POST /v1/guardrails/safe-pin</code>, <code>GET /v1/guardrails/export/{engine}</code>)</b></summary>

```bash
# 1. Native Safe Routing (Valhalla + PostGIS/H3 + Redis)
curl -X POST http://localhost:8000/v1/route \
  -H "Content-Type: application/json" \
  -d '{
    "origin": {"lat": 42.5063, "lon": 1.5218},
    "destination": {"lat": 42.5089, "lon": 1.5345},
    "departure_time": "2026-12-14T22:30:00Z",
    "profile": "safe"
  }'

# 2. Audit & Re-Rank Candidate Routes from Any External Router (Uber/99/DiDi/Google/OSRM)
curl -X POST http://localhost:8000/v1/guardrails/audit-routes \
  -H "Content-Type: application/json" \
  -d '{
    "time_bucket": 22,
    "preset": "uber_99_didi",
    "candidates": [
      {"route_id": "fast", "coordinates": [[-46.642, -23.553], [-46.638, -23.551]], "duration_seconds": 310, "distance_km": 1.4},
      {"route_id": "safe", "coordinates": [[-46.642, -23.553], [-46.635, -23.555]], "duration_seconds": 355, "distance_km": 1.7}
    ]
  }'

# 3. Snap Unsafe Pickup Pin to Safest Adjacent H3 Cell
curl -X POST http://localhost:8000/v1/guardrails/safe-pin \
  -H "Content-Type: application/json" \
  -d '{"lat": -23.551, "lon": -46.638, "time_bucket": 22, "max_walk_m": 280.0}'

# 4. Export Guardrails for Waze CIFS, GraphHopper, Google Routes v2, or Valhalla
curl -s "http://localhost:8000/v1/guardrails/export/waze_cifs?time_bucket=22" | jq
curl -s "http://localhost:8000/v1/guardrails/export/graphhopper?time_bucket=22" | jq
```

</details>

### 3. Run ETL, Training, Before-vs-After Benchmark & TensorBoard Locally (`uv`)
```bash
uv sync --python 3.12 --extra all --group dev

# 1. Train Model A (LightGBM + Keras HexRiskNet + 8-City Cross-City Eval) & Model B (WrongWaySeqNet)
uv run --python 3.12 python -m ml_risk.train \
  --gold-path data/warehouse/gold/multi_region/gold_risk_training_features.parquet \
  --output-dir models --tensorboard-dir logs/tensorboard

uv run --python 3.12 python -m ml_wrong_way.train \
  --gold-path data/warehouse/gold/multi_region/gold_wrong_way_sequences.parquet \
  --output-dir models --tensorboard-dir logs/tensorboard

# 2. Run 8-City Before-vs-After Problem Resolution Benchmark & Render Charts
uv run --python 3.12 python -m hexroute_sdk.resolution_benchmark
uv run --python 3.12 python -m data_pipeline.reports

# 3. Launch TensorBoard Interactive Report
uv run --python 3.12 tensorboard --logdir logs/tensorboard
```

### 4. Automated Tests & Linting
```bash
uv run --python 3.12 pytest -q --tb=short
uv run --python 3.12 ruff check api routing ml_risk ml_wrong_way data_pipeline hexroute_sdk tests
```

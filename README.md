# HexRoute — Global Location-Agnostic Safe Routing Engine

[![Open ETL in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maykonlincolnusa/HexRoute/blob/main/notebooks/01_hexroute_etl_open_apis_dw.ipynb)
[![Open ML/DL Training in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maykonlincolnusa/HexRoute/blob/main/notebooks/02_hexroute_ml_dl_colab_training.ipynb)

**HexRoute** é um sistema de roteamento veicular seguro, **agnóstico à localização**, projetado para resolver duas falhas críticas dos navegadores GPS tradicionais:

1. **Roteamento por áreas de risco** — evita atalhos perigosos, vias estruturalmente vulneráveis (baixa iluminação, vias estreitas/sem saída, pavimentação precária) e zonas críticas em tempo real.
2. **Roteamento na contramão e vias inválidas** — detecta divergências direcionais em trajetórias GPS contra a tag `oneway` do OpenStreetMap (OSM), além de armadilhas topológicas e erros de acesso veicular.

Em vez de gerar rotas com redes neurais ponta a ponta (sem garantias topológicas), o HexRoute adota uma **arquitetura híbrida**: um motor de grafos determinístico (**Valhalla**) acoplado a modelos de **Machine Learning & Deep Learning** (**LightGBM** + **PyTorch**) que reescrevem dinamicamente o custo das arestas indexadas em **Uber H3**:

$$C(e, t) = \text{Tempo}(e, t) + \alpha \cdot \text{Risco}(e, t) + \beta \cdot \text{ErroVia}(e)$$

---

## Arquitetura do Sistema

```mermaid
flowchart LR
    subgraph OpenAPIs["6 APIs Abertas (Zero API Key)"]
        A1["Overpass OSM<br/>(Morfologia Viária)"]
        A2["Open-Meteo<br/>(Clima & DEM 90m)"]
        A3["Osmose QA v0.3<br/>(Erros Topológicos)"]
        A4["OSM Notes v0.6<br/>(Crowdsourcing)"]
        A5["OSM GPX v0.6<br/>(Trajetórias GPS)"]
        A6["NYC Open Data<br/>(Colisões Reais)"]
    end

    subgraph DW["ETL & Medallion Data Warehouse"]
        B["Bronze<br/>(Parquet Raw)"]
        S["Silver Star Schema<br/>(DuckDB: dim_h3_cell, dim_time_bucket, facts)"]
        G["Gold Feature Store<br/>(20 Features Leak-Free + Sequências GPS)"]
        BQ["BigQuery DDL & Parquet Exporter"]
        B --> S --> G --> BQ
    end

    subgraph ML["Modelos ML & Deep Learning"]
        MA1["Modelo A1: LightGBM / GBDT<br/>(GroupKFold Espacial H3 res-6)"]
        MA2["Modelo A2: PyTorch HexRiskNet<br/>(Residual MLP + LayerNorm + MC Dropout)"]
        MB["Modelo B: PyTorch WrongWaySeqNet<br/>(1D-CNN + BiGRU + Auditor Topológico)"]
    end

    subgraph Serving["Serving & Motor de Roteamento"]
        PG["PostGIS + H3<br/>(risk_hexagons, hard_blocks, wrong_way_flags)"]
        RD["Redis<br/>(Cache-Aside Corredores & H3)"]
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

## Integrações com APIs Abertas (Zero Chave de API)

| Fonte | Dados Extraídos | Papel no Sistema |
| :--- | :--- | :--- |
| **Overpass API (OSM)** | `highway`, `lanes`, `width`, `lit`, `maxspeed`, `surface`, `sidewalk`, `oneway`, `noexit`, grau de nós e edificações | Features morfológicas agnósticas à cidade (`X`) e auditoria topológica |
| **Open-Meteo Forecast & Elevation** | Precipitação, visibilidade, vento, `is_day` horário + elevação DEM 90m | Gradiente de terreno, contexto temporal/climático e sinal dinâmico |
| **Osmose QA API v0.3** | Falhas de roteamento, desconexões e conflitos `oneway` no grafo OSM | Supervisão externa independente (`y`) e cross-check do Modelo B |
| **OSM Notes API v0.6** | Relatos multilíngues (EN/PT/ES) de contramão, via fechada, obra e risco | Sinal crowdsourced para `y` e camada dinâmica de risco |
| **OSM Public GPS Trackpoints v0.6** | Pontos GPX públicos anonimizados (`lat`, `lon`, `heading`, `speed_kmh`) | Mineração direcional real para o **Modelo B (`WrongWaySeqNet`)** |
| **NYC Open Data (Socrata `h9gi-nx95`)** | Sinistros reais (`crash_time`, feridos/fatais, geolocalização) | Ground truth externo objetivo (sem *target leakage*) em regiões suportadas |

---

## Engenharia de Dados: Medallion Data Warehouse & Design Anti-Leakage

Todo o pipeline em [`data_pipeline/`](data_pipeline/) estrutura os dados no padrão **Medallion** sobre **DuckDB + Parquet** com exportação pronta para **Google BigQuery** ([`bigquery_exporter.py`](data_pipeline/warehouse/bigquery_exporter.py)):

- **Bronze (`data/warehouse/bronze/<regiao>/`)**: snapshots Parquet brutos de cada API aberta.
- **Silver (`data/warehouse/silver/<regiao>/` + `hexroute.duckdb`)**: **Star Schema** com dimensões (`dim_h3_cell`, `dim_time_bucket`) e tabelas fato (`fact_weather_hourly`, `fact_qa_issues`, `fact_crowd_notes`, `fact_gps_points`).
- **Gold (`data/warehouse/gold/<regiao>/`)**: Feature Store consolidada com **vizinhança espacial H3 k-ring (`h3.grid_disk(cell, 1)`)**, blocos espaciais `h3.cell_to_parent(cell, 6)` e janelas sequenciais `(16, 6)` para detecção de contramão.

### Separação Estrita Anti-Leakage (`X` vs `y`)
Para garantir aprendizado genuíno e generalização geográfica, as **20 features de entrada (`RISK_FEATURE_COLUMNS`)** contêm **apenas** morfologia viária OSM, agregações espaciais de vizinhança H3, declividade DEM, ciclo horário (`hour_sin`, `hour_cos`, `is_night`) e clima. Sinais de sinistros (`open_crashes`), QA (`osmose_qa`) e notas (`osm_notes`) são **estritamente isolados no alvo `y`**, nunca entrando em `X`.

---

## Resultados Reais Observados (Coleta Multi-Região + Treinamento)

### 1. Extração Multi-Região Real (6 APIs Abertas, 0 Warnings)

| Região | Vias OSM | Células H3 (res-9) | Issues Osmose | OSM Notes | Pontos GPS | Colisões Reais | Linhas Gold (`H3 × 24h`) | Sequências Contramão |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`manhattan_midtown`** | 2.696 | 37 | 500 | 19 | 5.000 | **2.000** | 888 | 268 |
| **`sao_paulo_centro`** | 1.838 | 44 | 500 | 10 | 5.000 | — | 1.056 | 268 |
| **`lisboa_baixa`** | 2.918 | 35 | 500 | 85 | 5.000 | — | 840 | 314 |
| **`andorra_center`** | 1.210 | 44 | 421 | 25 | 5.000 | — | 1.056 | 214 |
| **Consolidado (`multi_region`)** | **8.662** | **160** | **1.921** | **139** | **20.000** | **2.000** | **3.840** | **1.064** *(169 positivas)* |

### 2. Modelo A — Predição de Risco Espaço-Temporal (Validação Espacial `GroupKFold` por Bloco H3 res-6)
Dataset real consolidado (`train_rows = 2.784`, `val_rows = 1.056`, hardware local Apple Silicon `mps`):

| Arquitetura | RMSE ↓ | MAE ↓ | ROC-AUC ↑ | Brier Score ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Tree Baseline (`HistGradientBoostingRegressor` fallback local; LightGBM nativo no Linux/Colab) | 0.2998 | 0.2351 | 0.7212 | 0.2151 |
| **PyTorch `HexRiskNet` (Residual MLP + `LayerNorm` + `SiLU` + MC Dropout)** | **0.2380** | **0.1934** | **0.8555** | **0.1697** |
| Ensemble Híbrido (`0.55 Tree + 0.45 HexRiskNet`) | 0.2568 | 0.2063 | 0.8037 | 0.1857 |

### 3. Modelo B — Detector de Contramão (`WrongWaySeqNet`: 1D-CNN + BiGRU)
Treinado sobre **1.064 sequências GPS reais** extraídas do OSM + 600 sequências sintéticas balanceadas (`total = 1.664`, `val_rows = 333`, GPU `mps`):

| Métrica | Valor |
| :--- | :---: |
| **ROC-AUC** | **0.9978** |
| **F1-Score** | **0.9484** |
| **Precision** | **0.9099** |
| **Recall** | **0.9902** |

---

## Estrutura do Repositório

```text
HexRoute/
├── api/                 # FastAPI async, SQLAlchemy 2.0 (PostGIS), Redis cache-aside, endpoints /v1/*
├── routing/             # Cliente Valhalla (/route, /trace_attributes), perfis alpha/beta, H3 -> exclude_polygons
├── data_pipeline/       # 6 extractors assíncronos, agregador H3 k-ring, DuckDB Medallion DW, sync PostGIS, BigQuery
├── ml_risk/             # Modelo A: features leak-free, GroupKFold espacial, LightGBM + PyTorch HexRiskNet
├── ml_wrong_way/        # Modelo B: map-matching, TopologyAuditor, PyTorch WrongWaySeqNet (1D-CNN + BiGRU)
├── notebooks/           # Notebooks prontos para Google Colab (ETL + Data Warehouse e Treinamento GPU)
├── infra/               # Dockerfile, schema SQL PostGIS (tabelas particionadas + GiST), volume Valhalla
├── tests/               # Suíte pytest (23 testes unitários e de integração)
└── docker-compose.yml   # PostGIS + Redis + Valhalla + API FastAPI
```

---

## Como Executar

### 1. Subir a Stack Completa com Docker Compose
```bash
cp .env.example .env
docker compose up --build -d
```

Verificar saúde das dependências e solicitar uma rota segura (`safe` | `balanced` | `fast`):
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

Outros endpoints disponíveis:
- `POST /v1/telemetry/gps` — ingestão em lote de telemetria GPS na tabela particionada `gps_trajectories`.
- `POST /v1/constraints/hard-blocks` — cadastro de polígonos de bloqueio absoluto (`GeoJSON Polygon`/`MultiPolygon`).
- `POST /v1/etl/trigger` — dispara o pipeline ETL + Medallion DW para qualquer BBox.
- `GET /v1/models/status` — status dos artefatos treinados e métricas em `models/`.

### 2. Executar ETL & Treinamento Localmente (`uv`)
```bash
uv sync --python 3.12 --extra all --group dev

# ETL em qualquer BBox do planeta
uv run --python 3.12 python -m data_pipeline.pipeline \
  --region sao_paulo_centro \
  --bbox="-46.648,-23.558,-46.630,-23.544"

# Treinamento Modelo A e Modelo B
uv run --python 3.12 python -m ml_risk.train \
  --gold-path data/warehouse/gold/multi_region/gold_risk_training_features.parquet \
  --output-dir models

uv run --python 3.12 python -m ml_wrong_way.train \
  --gold-path data/warehouse/gold/multi_region/gold_wrong_way_sequences.parquet \
  --output-dir models
```

### 3. Executar Treinamento GPU no Google Colab
Abra os notebooks diretamente no Google Colab com 1 clique:
1. [![Open ETL in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maykonlincolnusa/HexRoute/blob/main/notebooks/01_hexroute_etl_open_apis_dw.ipynb) [`notebooks/01_hexroute_etl_open_apis_dw.ipynb`](notebooks/01_hexroute_etl_open_apis_dw.ipynb) — extrai dados das 6 APIs abertas para múltiplas cidades, popula o Data Warehouse DuckDB Medallion e exporta para BigQuery.
2. [![Open ML/DL Training in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maykonlincolnusa/HexRoute/blob/main/notebooks/02_hexroute_ml_dl_colab_training.ipynb) [`notebooks/02_hexroute_ml_dl_colab_training.ipynb`](notebooks/02_hexroute_ml_dl_colab_training.ipynb) — treina LightGBM + `HexRiskNet` (com MC Dropout) + `WrongWaySeqNet` em GPU T4/L4/A100 e gera `hexroute_trained_models.zip` para deploy em `models/`.

### 4. Testes Automatizados e Qualidade
```bash
uv run --python 3.12 pytest -q --tb=short
uv run --python 3.12 ruff check api routing ml_risk ml_wrong_way data_pipeline tests
```
*(23 testes unitários e de integração passando cobrindo costing, geometria H3/Valhalla, parsers das 6 APIs abertas, DuckDB Medallion DW, BigQuery DDL, treino/inferência dos Modelos A e B e endpoints FastAPI).*

CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Risk hexagons (Uber H3 res 9/10 + time bucket 0-23)
CREATE TABLE IF NOT EXISTS risk_hexagons (
    h3_index VARCHAR(15) NOT NULL,
    h3_res SMALLINT NOT NULL CHECK (h3_res IN (9, 10)),
    time_bucket SMALLINT NOT NULL CHECK (time_bucket BETWEEN 0 AND 23),
    structural_score REAL NOT NULL CHECK (structural_score BETWEEN 0.0 AND 1.0),
    dynamic_score REAL NOT NULL DEFAULT 0.0 CHECK (dynamic_score BETWEEN 0.0 AND 1.0),
    composite_risk REAL NOT NULL CHECK (composite_risk BETWEEN 0.0 AND 1.0),
    geom GEOMETRY(Polygon, 4326) NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (h3_index, time_bucket)
);

CREATE INDEX IF NOT EXISTS idx_risk_hexagons_geom
    ON risk_hexagons USING GIST (geom);

CREATE INDEX IF NOT EXISTS idx_risk_hexagons_time_risk
    ON risk_hexagons (time_bucket, composite_risk DESC);

-- 2. Hard block polygons (absolute exclusions independent of costing weights)
CREATE TABLE IF NOT EXISTS hard_block_polygons (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(255) NOT NULL,
    reason VARCHAR(32) NOT NULL CHECK (reason IN ('risk_zone', 'wrong_way_corridor', 'infrastructure', 'manual')),
    severity SMALLINT NOT NULL DEFAULT 5 CHECK (severity BETWEEN 1 AND 5),
    active BOOLEAN NOT NULL DEFAULT TRUE,
    valid_from TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    valid_until TIMESTAMPTZ NULL,
    geom GEOMETRY(MultiPolygon, 4326) NOT NULL,
    source VARCHAR(128) NOT NULL DEFAULT 'manual',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_hard_block_polygons_geom
    ON hard_block_polygons USING GIST (geom);

CREATE INDEX IF NOT EXISTS idx_hard_block_polygons_active_window
    ON hard_block_polygons (valid_from, valid_until)
    WHERE active = TRUE;

-- 3. GPS trajectories (partitioned by recorded_at for scalable map-matching ingestion)
CREATE TABLE IF NOT EXISTS gps_trajectories (
    id BIGSERIAL,
    trip_id UUID NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL,
    lat DOUBLE PRECISION NOT NULL CHECK (lat BETWEEN -90 AND 90),
    lon DOUBLE PRECISION NOT NULL CHECK (lon BETWEEN -180 AND 180),
    heading REAL NOT NULL CHECK (heading >= 0.0 AND heading < 360.0),
    speed_kmh REAL NOT NULL CHECK (speed_kmh >= 0.0),
    h3_index_res10 VARCHAR(15) NOT NULL,
    geom GEOMETRY(Point, 4326) NOT NULL,
    PRIMARY KEY (id, recorded_at)
) PARTITION BY RANGE (recorded_at);

CREATE TABLE IF NOT EXISTS gps_trajectories_default
    PARTITION OF gps_trajectories DEFAULT;

CREATE INDEX IF NOT EXISTS idx_gps_trajectories_geom
    ON gps_trajectories USING GIST (geom);

CREATE INDEX IF NOT EXISTS idx_gps_trajectories_trip_time
    ON gps_trajectories (trip_id, recorded_at);

CREATE INDEX IF NOT EXISTS idx_gps_trajectories_h3
    ON gps_trajectories (h3_index_res10);

-- 4. Wrong-way flags (statistical directional divergence against OSM oneway)
CREATE TABLE IF NOT EXISTS wrong_way_flags (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    osm_way_id BIGINT NOT NULL,
    h3_index VARCHAR(15) NOT NULL,
    osm_oneway_tag VARCHAR(16) NOT NULL,
    observed_dominant_bearing REAL NOT NULL CHECK (observed_dominant_bearing >= 0.0 AND observed_dominant_bearing < 360.0),
    conflict_ratio REAL NOT NULL CHECK (conflict_ratio BETWEEN 0.0 AND 1.0),
    sample_count INTEGER NOT NULL DEFAULT 0 CHECK (sample_count >= 0),
    confidence REAL NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    status VARCHAR(16) NOT NULL DEFAULT 'suspected' CHECK (status IN ('suspected', 'confirmed', 'dismissed')),
    geom GEOMETRY(LineString, 4326) NOT NULL,
    detected_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (osm_way_id, h3_index)
);

CREATE INDEX IF NOT EXISTS idx_wrong_way_flags_geom
    ON wrong_way_flags USING GIST (geom);

CREATE INDEX IF NOT EXISTS idx_wrong_way_flags_confirmed
    ON wrong_way_flags (confidence DESC)
    WHERE status = 'confirmed';

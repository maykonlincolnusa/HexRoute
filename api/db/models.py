from datetime import datetime
from typing import Any
from uuid import UUID

from geoalchemy2 import Geometry
from sqlalchemy import BigInteger, Boolean, DateTime, Float, Integer, SmallInteger, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class RiskHexagon(Base):
    __tablename__ = "risk_hexagons"

    h3_index: Mapped[str] = mapped_column(String(15), primary_key=True)
    h3_res: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    time_bucket: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    structural_score: Mapped[float] = mapped_column(Float, nullable=False)
    dynamic_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    composite_risk: Mapped[float] = mapped_column(Float, nullable=False)
    geom: Mapped[Any] = mapped_column(Geometry("POLYGON", srid=4326), nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class HardBlockPolygon(Base):
    __tablename__ = "hard_block_polygons"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    reason: Mapped[str] = mapped_column(String(32), nullable=False)
    severity: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=5)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    valid_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    geom: Mapped[Any] = mapped_column(Geometry("MULTIPOLYGON", srid=4326), nullable=False)
    source: Mapped[str] = mapped_column(String(128), nullable=False, default="manual")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class GPSTrajectory(Base):
    __tablename__ = "gps_trajectories"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    trip_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    lat: Mapped[float] = mapped_column(Float, nullable=False)
    lon: Mapped[float] = mapped_column(Float, nullable=False)
    heading: Mapped[float] = mapped_column(Float, nullable=False)
    speed_kmh: Mapped[float] = mapped_column(Float, nullable=False)
    h3_index_res10: Mapped[str] = mapped_column(String(15), nullable=False)
    geom: Mapped[Any] = mapped_column(Geometry("POINT", srid=4326), nullable=False)


class WrongWayFlag(Base):
    __tablename__ = "wrong_way_flags"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    osm_way_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    h3_index: Mapped[str] = mapped_column(String(15), nullable=False)
    osm_oneway_tag: Mapped[str] = mapped_column(String(16), nullable=False)
    observed_dominant_bearing: Mapped[float] = mapped_column(Float, nullable=False)
    conflict_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="suspected")
    geom: Mapped[Any] = mapped_column(Geometry("LINESTRING", srid=4326), nullable=False)
    detected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

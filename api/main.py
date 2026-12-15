from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from redis.asyncio import Redis

from api.config import get_settings
from api.db.session import create_engine, create_session_factory
from api.routers import guardrails_router, health_router, route_router, telemetry_router
from routing.valhalla_client import ValhallaClient


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    engine = create_engine(settings.database_url)
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    valhalla_client = ValhallaClient(base_url=settings.valhalla_url)

    app.state.engine = engine
    app.state.session_factory = create_session_factory(engine)
    app.state.redis = redis
    app.state.valhalla_client = valhalla_client

    try:
        yield
    finally:
        await valhalla_client.aclose()
        await redis.aclose()
        await engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(
        title="HexRoute Safe Routing & Guardrails Component API",
        version="0.2.0",
        description=(
            "Pluggable location-agnostic safe routing and map-integrity component "
            "for mobility & navigation platforms."
        ),
        lifespan=lifespan,
    )
    app.include_router(health_router)
    app.include_router(route_router)
    app.include_router(telemetry_router)
    app.include_router(guardrails_router)
    return app


app = create_app()

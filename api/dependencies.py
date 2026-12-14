from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from api.config import Settings, get_settings
from api.repositories.constraints_repo import ConstraintsRepository
from api.services.safe_routing_service import SafeRoutingService
from routing.valhalla_client import ValhallaClient


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    session_factory = request.app.state.session_factory
    async with session_factory() as session:
        yield session


def get_redis(request: Request) -> Redis | None:
    return getattr(request.app.state, "redis", None)


def get_valhalla_client(request: Request) -> ValhallaClient:
    return request.app.state.valhalla_client


def get_constraints_repository(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    redis: Annotated[Redis | None, Depends(get_redis)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ConstraintsRepository:
    return ConstraintsRepository(
        session=session,
        redis=redis,
        cache_ttl_seconds=settings.cache_ttl_seconds,
    )


def get_safe_routing_service(
    repo: Annotated[ConstraintsRepository, Depends(get_constraints_repository)],
    valhalla: Annotated[ValhallaClient, Depends(get_valhalla_client)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> SafeRoutingService:
    return SafeRoutingService(
        repo=repo,
        valhalla_client=valhalla,
        max_exclude_polygons=settings.max_exclude_polygons,
        h3_res=settings.h3_default_resolution,
    )

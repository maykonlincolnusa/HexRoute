from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies import get_safe_routing_service
from api.schemas.routing import RouteRequest, RouteResponse
from api.services.safe_routing_service import SafeRoutingService
from routing.valhalla_client import ValhallaError, ValhallaNoPathError

router = APIRouter(prefix="/v1", tags=["routing"])


@router.post("/route", response_model=RouteResponse)
async def create_safe_route(
    payload: RouteRequest,
    service: Annotated[SafeRoutingService, Depends(get_safe_routing_service)],
) -> RouteResponse:
    try:
        return await service.calculate_safe_route(payload)
    except ValhallaNoPathError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"No safe route available under active hard constraints: {exc}",
        ) from exc
    except ValhallaError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Routing engine error: {exc}",
        ) from exc

from api.routers.health import router as health_router
from api.routers.route import router as route_router
from api.routers.telemetry import router as telemetry_router

__all__ = ["health_router", "route_router", "telemetry_router"]

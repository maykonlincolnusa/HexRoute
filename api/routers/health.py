from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check(request: Request) -> JSONResponse:
    db_ok = False
    redis_ok = False
    valhalla_ok = False

    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is not None:
        try:
            async with session_factory() as session:
                await session.execute(text("SELECT 1"))
            db_ok = True
        except Exception:
            db_ok = False

    redis = getattr(request.app.state, "redis", None)
    if redis is not None:
        try:
            redis_ok = bool(await redis.ping())
        except Exception:
            redis_ok = False

    valhalla_client = getattr(request.app.state, "valhalla_client", None)
    if valhalla_client is not None:
        valhalla_ok = await valhalla_client.health()

    all_ok = db_ok and redis_ok and valhalla_ok
    return JSONResponse(
        status_code=200 if all_ok else 503,
        content={
            "status": "ok" if all_ok else "degraded",
            "dependencies": {
                "postgis": db_ok,
                "redis": redis_ok,
                "valhalla": valhalla_ok,
            },
        },
    )

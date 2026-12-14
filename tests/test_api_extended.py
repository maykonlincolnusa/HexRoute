import json
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from api.config import Settings, get_settings
from api.dependencies import get_db_session
from api.routers import telemetry_router


class _FakeResult:
    def __init__(self, scalar_val: str = "11111111-1111-1111-1111-111111111111") -> None:
        self._scalar_val = scalar_val

    def scalar_one(self) -> str:
        return self._scalar_val


class FakeAsyncSession:
    def __init__(self) -> None:
        self.executed: list[tuple[str, dict[str, Any]]] = []
        self.committed = False

    async def execute(self, stmt: Any, params: dict[str, Any]) -> _FakeResult:
        self.executed.append((str(stmt), params))
        return _FakeResult()

    async def commit(self) -> None:
        self.committed = True


async def test_telemetry_and_hard_blocks_and_model_status(tmp_path):
    (tmp_path / "model_a_keras.keras").write_bytes(b"stub")
    (tmp_path / "model_a_metrics.json").write_text('{"ensemble_metrics": {"rmse": 0.12}}')

    fake_session = FakeAsyncSession()
    app = FastAPI()
    app.include_router(telemetry_router)
    app.dependency_overrides[get_db_session] = lambda: fake_session
    app.dependency_overrides[get_settings] = lambda: Settings(models_dir=str(tmp_path))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        gps_resp = await client.post(
            "/v1/telemetry/gps",
            json={
                "points": [
                    {
                        "trip_id": "11111111-1111-1111-1111-111111111111",
                        "recorded_at": "2026-12-14T21:00:00Z",
                        "lat": -23.5505,
                        "lon": -46.6333,
                        "heading": 180.0,
                        "speed_kmh": 42.0,
                    }
                ]
            },
        )
        assert gps_resp.status_code == 201
        assert gps_resp.json()["inserted"] == 1
        assert fake_session.committed

        hb_resp = await client.post(
            "/v1/constraints/hard-blocks",
            json={
                "name": "Bridge Collapse",
                "reason": "infrastructure",
                "severity": 5,
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [-46.64, -23.56],
                            [-46.63, -23.56],
                            [-46.63, -23.55],
                            [-46.64, -23.55],
                            [-46.64, -23.56],
                        ]
                    ],
                },
            },
        )
        assert hb_resp.status_code == 201
        assert hb_resp.json()["active"] is True

        models_resp = await client.get("/v1/models/status")
        assert models_resp.status_code == 200
        mdata = models_resp.json()
        assert mdata["artifacts"]["model_a_keras"] is True
        assert mdata["metrics"]["model_a"]["ensemble_metrics"]["rmse"] == 0.12


def test_colab_notebooks_are_valid_nbformat_v4():
    for nb_name in (
        "01_hexroute_etl_open_apis_dw.ipynb",
        "02_hexroute_ml_dl_colab_training.ipynb",
    ):
        path = Path("notebooks") / nb_name
        assert path.exists()
        nb = json.loads(path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 5

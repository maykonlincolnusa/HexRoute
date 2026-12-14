from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://hexroute:hexroute@postgis:5432/hexroute"
    redis_url: str = "redis://redis:6379/0"
    valhalla_url: str = "http://valhalla:8002"
    cache_ttl_seconds: int = 60
    max_exclude_polygons: int = 25
    h3_default_resolution: int = 9
    models_dir: str = "models"
    warehouse_dir: str = "data/warehouse"
    enable_live_weather_signal: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()

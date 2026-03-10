from __future__ import annotations

from typing import Literal
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- Required ---
    openai_api_key: SecretStr

    # --- Application ---
    environment: Literal["development", "staging", "production"] = "development"
    port: int = 8000
    log_level: str = "INFO"

    # --- FAISS ---
    faiss_index_path: str = "faiss_index"

    # --- LLM ---
    openai_model: str = "gpt-4o"
    llm_max_tokens: int = 1024
    llm_timeout_seconds: float = 60.0

    # --- CORS ---
    # Comma-separated origins; override via CORS_ORIGINS env var
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:8000"]

    # --- Observability ---
    enable_metrics: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        secrets_dir="/run/secrets",
        case_sensitive=False,
    )


settings = Settings()

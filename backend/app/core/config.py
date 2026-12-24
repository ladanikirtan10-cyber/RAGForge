"""Settings from environment variables or a ``.env`` file."""

import re
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_engine.embeddings import DEFAULT_MODEL
from rag_engine.ingestion import IngestionConfig
from rag_engine.reranking import DEFAULT_RERANKER

VERSION = "0.1.0"
_MEBIBYTE = 1024 * 1024


class Settings(BaseSettings):
    """Every setting. The variable is the field name in capitals with the prefix ``RAGFORGE_``."""

    model_config = SettingsConfigDict(
        env_prefix="RAGFORGE_", env_file=".env", extra="ignore", env_ignore_empty=True
    )

    database_url: str
    """Such as ``postgresql+psycopg://user:password@localhost:5432/ragforge``."""
    stateless: bool = False
    """For servers that come and go, such as on Vercel. Files and vectors are kept in the database,
    several servers may run at once, and indexing ends before the request that asked for it."""
    jwt_secret: SecretStr
    token_minutes: int = Field(default=720, ge=5)
    allow_registration: bool = True
    storage_dir: Path = Path("storage")
    cors_origins: list[str] = Field(default_factory=list)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    embedding_model: str = DEFAULT_MODEL
    reranker_model: str = DEFAULT_RERANKER
    bm25_k1: float = Field(default=1.5, ge=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)

    llm_provider: Literal["ollama", "openai"] = "ollama"
    """``openai`` stands for any server with an OpenAI-compatible API."""
    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:3b"
    llm_api_key: SecretStr | None = None
    llm_vercel_identity: bool = False
    """Use the short-lived token that Vercel adds to each request instead of a key. Vercel's AI
    Gateway accepts it. On other servers a client could send any token it likes."""
    llm_reasoning_effort: Literal["low", "medium", "high"] | None = None
    """For models that think before they answer, such as gpt-oss."""
    llm_context_window: int = Field(default=8192, ge=1024)

    max_file_mb: int = Field(default=50, ge=1)
    max_expanded_mb: int = Field(default=500, ge=1)
    max_pages: int = Field(default=5000, ge=1)
    max_characters: int = Field(default=20_000_000, ge=1)

    rate_limit_auth: int = Field(default=10, ge=1)
    """Logins and registrations per minute and address."""
    rate_limit_query: int = Field(default=30, ge=1)
    """Questions, uploads and evaluations per minute and user."""
    rate_limit_default: int = Field(default=600, ge=1)
    """All requests per minute and user."""

    @field_validator("database_url")
    @classmethod
    def _with_driver(cls, value: str) -> str:
        """Hosting providers leave out the driver, or use the old name of the scheme."""
        return re.sub("^postgres(ql)?://", "postgresql+psycopg://", value)

    @field_validator("jwt_secret")
    @classmethod
    def _strong_secret(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value()) < 32:
            raise ValueError("must have at least 32 characters; try: openssl rand -hex 32")
        return value

    @property
    def ingestion(self) -> IngestionConfig:
        """Limits for the ingestion engine."""
        return IngestionConfig(
            max_file_bytes=self.max_file_mb * _MEBIBYTE,
            max_expanded_bytes=self.max_expanded_mb * _MEBIBYTE,
            max_pages=self.max_pages,
            max_characters=self.max_characters,
        )

    @property
    def documents_dir(self) -> Path:
        """Where uploaded files are kept."""
        return self.storage_dir / "documents"

    @property
    def index_path(self) -> Path:
        """Where vectors are saved."""
        return self.storage_dir / "index" / "vectors.npz"

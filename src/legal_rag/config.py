import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class DataConfig(BaseModel):
    corpus_path: Path = Path("data/doanh_nghiep_corpus.jsonl")


class ChunkingConfig(BaseModel):
    max_words_per_chunk: int = 180
    fallback_chunk_size: int = 1000
    fallback_chunk_overlap: int = 150


class EmbeddingConfig(BaseModel):
    model_name: str = "BAAI/bge-m3"
    device: str = "auto"
    batch_size: int = 32
    normalize: bool = True


class QdrantConfig(BaseModel):
    mode: Literal["local", "remote"] = "local"
    path: Path = Path("qdrant_storage")
    url: str | None = None
    collection_name: str = "vietnamese_legal_doanh_nghiep"


class RetrievalConfig(BaseModel):
    top_k: int = 5
    score_threshold: float | None = None


class LLMConfig(BaseModel):
    provider: Literal["gemini", "openai", "ollama", "none"] = "gemini"
    model: str = "gemini-3.5-flash-lite"
    temperature: float = 0.1
    max_tokens: int = 1024
    timeout: float = 60.0
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data: DataConfig = Field(default_factory=DataConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

    # Secrets loaded from environment / .env
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    qdrant_api_key: str | None = Field(default=None, alias="QDRANT_API_KEY")


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load non-secret config from YAML and merge with environment/.env secrets."""
    load_dotenv(override=False)
    env_cfg = os.getenv("CONFIG_PATH")
    explicit = config_path is not None or bool(env_cfg)
    cfg_path = Path(config_path or env_cfg or "config.yaml")
    if explicit and not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    yaml_data: dict = {}
    if cfg_path.exists():
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            yaml_data = loaded
    return Settings(**yaml_data)

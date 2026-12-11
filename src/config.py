"""Centralized configuration loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseModel):
    """Runtime settings for Siemens Equipment Troubleshooting Agent."""

    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini").lower()
    llm_model: str = os.getenv("LLM_MODEL", "gemini-2.0-flash")
    mock_llm: bool = os.getenv("MOCK_LLM", "true").lower() in ("1", "true", "yes", "on")

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")

    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    data_dir: Path = PROJECT_ROOT / os.getenv("DATA_DIR", "data")
    manuals_dir: Path = PROJECT_ROOT / os.getenv("DATA_DIR", "data") / "manuals"
    sensors_dir: Path = PROJECT_ROOT / os.getenv("DATA_DIR", "data") / "sensors"
    history_dir: Path = PROJECT_ROOT / os.getenv("DATA_DIR", "data") / "service_history"
    chroma_persist_dir: Path = PROJECT_ROOT / os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db")
    audit_log_path: Path = PROJECT_ROOT / os.getenv("AUDIT_LOG_PATH", "data/audit_log.jsonl")
    checkpoint_db_path: Path = PROJECT_ROOT / os.getenv("CHECKPOINT_DB_PATH", "data/checkpoints.sqlite")
    fleet_assignments_path: Path = PROJECT_ROOT / os.getenv("DATA_DIR", "data") / "fleet_assignments.json"
    equipment_registry_path: Path = PROJECT_ROOT / os.getenv("DATA_DIR", "data") / "equipment_registry.json"

    mcp_server_script: Path = PROJECT_ROOT / os.getenv("MCP_SERVER_SCRIPT", "src/mcp_server/server.py")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings, reading current env vars if needed."""
    return Settings()

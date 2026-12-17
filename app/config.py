"""Central configuration, loaded from environment variables or a .env file (prefix DOCAGENT_)."""
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="DOCAGENT_", extra="ignore")

    # Folders
    source_dir: Path = Path("data/inbox")        # messy folder to organise
    target_dir: Path = Path("data/organized")    # clean output tree
    work_dir: Path = Path(".docagent")           # vector DB, plan, cache, audit log, reports

    # LLM (open-source model served locally by Ollama)
    llm_model: str = "qwen2.5:3b-instruct"
    ollama_base_url: str = "http://localhost:11434"
    llm_temperature: float = 0.0
    max_chars_for_llm: int = 6000                # content sent to the LLM per document

    # Embeddings / retrieval
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    similar_docs_k: int = 5
    category_k: int = 5

    # Files
    allowed_extensions: set[str] = {".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx", ".json", ".html"}
    file_operation: Literal["copy", "move"] = "copy"

    # Human-in-the-loop policy
    require_approval_for_all: bool = True        # every file operation needs a human "yes"
    auto_approve_min_confidence: float = 0.90    # used only if require_approval_for_all is False
    low_confidence_threshold: float = 0.60       # highlighted in the audit report

    @property
    def chroma_dir(self) -> Path:
        return self.work_dir / "chroma"

    @property
    def plan_path(self) -> Path:
        return self.work_dir / "plan.json"

    @property
    def cache_path(self) -> Path:
        return self.work_dir / "analysis_cache.json"

    @property
    def audit_path(self) -> Path:
        return self.work_dir / "audit_log.jsonl"

    @property
    def reports_dir(self) -> Path:
        return self.work_dir / "reports"


settings = Settings()


def ensure_dirs() -> None:
    for d in (settings.source_dir, settings.target_dir, settings.work_dir, settings.reports_dir):
        Path(d).mkdir(parents=True, exist_ok=True)

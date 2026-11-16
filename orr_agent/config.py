"""Runtime settings, read from the environment with local defaults."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


ROOT = Path(os.getenv("ORR_ROOT", Path(__file__).resolve().parent.parent))


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_max_tokens: int
    max_tool_rounds: int
    rag_mcp_url: str
    rag_mcp_host: str
    raw_dir: Path
    processed_dir: Path
    evidence_dir: Path
    dft_dir: Path
    runs_dir: Path


def load_dotenv(path: Path) -> None:
    """Fill unset variables from a simple KEY=VALUE file; empty values are skipped."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            if value.strip():
                os.environ.setdefault(key.strip(), value.strip())


def load_settings() -> Settings:
    # llm.env holds the model endpoint and key, kept apart so it is never committed; it wins over .env.
    load_dotenv(ROOT / "llm.env")
    load_dotenv(ROOT / ".env")
    data = ROOT / "data"
    return Settings(
        llm_base_url=os.getenv("ORR_LLM_BASE_URL", "http://localhost:8000/v1"),
        llm_api_key=os.getenv("ORR_LLM_API_KEY", "EMPTY"),
        llm_model=os.getenv("ORR_LLM_MODEL", "deepseek-ai/DeepSeek-V4-Flash"),
        llm_max_tokens=int(os.getenv("ORR_LLM_MAX_TOKENS", "16000")),
        max_tool_rounds=int(os.getenv("ORR_MAX_TOOL_ROUNDS", "12")),
        rag_mcp_url=os.getenv("ORR_RAG_MCP_URL", "http://127.0.0.1:8093/mcp"),
        rag_mcp_host=os.getenv("ORR_RAG_MCP_HOST", ""),
        raw_dir=data / "raw",
        processed_dir=data / "processed",
        evidence_dir=data / "evidence",
        dft_dir=data / "dft",
        runs_dir=ROOT / "runs",
    )

"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"
_BACKEND_ENV = Path(__file__).resolve().parents[1] / ".env"


class Settings(BaseSettings):
    """Runtime settings for the Agentic Research Assistant backend."""

    model_config = SettingsConfigDict(
        env_file=[str(_ROOT_ENV), str(_BACKEND_ENV)],
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Agentic Research Assistant"
    app_version: str = "1.0.0"

    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"

    searxng_url: str = "http://localhost:8080"

    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    cors_origins: str = (
        "http://localhost:5173,http://localhost:5174,http://localhost:3000,"
        "http://127.0.0.1:5173,http://127.0.0.1:5174"
    )

    max_research_iterations: int = 2
    searxng_results_per_query: int = 5
    page_fetch_timeout_seconds: int = 10
    llm_request_timeout_seconds: int = 60
    llm_temperature: float = 0.2

    # Output token budgets (account for Groq TPM/OTPM limits; grant modest headroom only to denser agents)
    llm_max_output_tokens: int = 350
    llm_planner_max_tokens: Optional[int] = None
    llm_agent_max_tokens: Optional[int] = None
    llm_agent_background_max_tokens: Optional[int] = None
    llm_agent_literature_max_tokens: Optional[int] = 450
    llm_agent_technical_max_tokens: Optional[int] = None
    llm_agent_analysis_max_tokens: Optional[int] = 450
    llm_reflection_max_tokens: Optional[int] = None
    llm_gap_analysis_max_tokens: Optional[int] = None
    llm_synthesis_max_tokens: int = 600
    llm_ieee_max_tokens: int = 850

    # Reasoning & JSON resilience controls
    llm_reasoning_effort: Optional[str] = "none"
    llm_json_max_retries: int = 2
    llm_truncation_retry_step_tokens: int = 150
    llm_truncation_retry_max_tokens: int = 650

    # Groq concurrency, pacing, and HTTP 429 retry controls
    llm_max_concurrency: int = 1
    llm_min_request_interval_seconds: float = 2.0
    llm_max_retries: int = 6
    llm_retry_base_delay_seconds: float = 5.0
    llm_retry_max_delay_seconds: float = 65.0
    llm_min_rate_limit_wait_seconds: float = 5.0

    # Prompt context bounding to reduce token usage
    agent_source_excerpt_chars: int = 800
    agent_max_sources_in_prompt: int = 6

    def stage_max_tokens(self, stage: str) -> int:
        """Return configured max output tokens for a workflow stage."""
        overrides = {
            "planner": self.llm_planner_max_tokens,
            "agent": self.llm_agent_max_tokens,
            "agent_background": self.llm_agent_background_max_tokens,
            "agent_literature": self.llm_agent_literature_max_tokens,
            "agent_technical": self.llm_agent_technical_max_tokens,
            "agent_analysis": self.llm_agent_analysis_max_tokens,
            "reflection": self.llm_reflection_max_tokens,
            "gap_analysis": self.llm_gap_analysis_max_tokens,
            "synthesis": self.llm_synthesis_max_tokens,
            "ieee": self.llm_ieee_max_tokens,
        }
        val = overrides.get(stage)
        if val is not None and val > 0:
            return val
        if stage.startswith("agent_") and self.llm_agent_max_tokens is not None and self.llm_agent_max_tokens > 0:
            return self.llm_agent_max_tokens
        return max(100, self.llm_max_output_tokens)

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def has_valid_groq_key(self) -> bool:
        key = (self.groq_api_key or "").strip()
        return bool(key) and key != "your_groq_api_key_here" and not key.startswith("placeholder")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()

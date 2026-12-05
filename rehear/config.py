"""Konfiguracja z .env / zmiennych środowiskowych."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASR_URL = "https://para-manga-tapes-graphical.trycloudflare.com/asr/transcribe"


@dataclass(frozen=True)
class Config:
    asr_url: str
    llm_base_url: str
    llm_model: str
    llm_api_key: str
    data_dir: Path
    cache_dir: Path
    out_dir: Path
    asr_timeout: float = 120.0
    asr_max_retries: int = 3
    asr_backoff_base: float = 2.0
    llm_timeout: float = 60.0
    hf_token: str = ""


def load_config() -> Config:
    load_dotenv(PROJECT_ROOT / ".env")
    return Config(
        asr_url=os.getenv("REHEAR_ASR_URL", DEFAULT_ASR_URL),
        llm_base_url=os.getenv("REHEAR_LLM_BASE_URL", ""),
        llm_model=os.getenv("REHEAR_LLM_MODEL", "gpt-oss-local"),
        llm_api_key=os.getenv("REHEAR_LLM_API_KEY", ""),
        data_dir=Path(os.getenv("REHEAR_DATA_DIR", "data")),
        cache_dir=Path(os.getenv("REHEAR_CACHE_DIR", "cache")),
        out_dir=Path(os.getenv("REHEAR_OUT_DIR", "outputs")),
        llm_timeout=float(os.getenv("REHEAR_LLM_TIMEOUT", "60")),
        hf_token=os.getenv("REHEAR_HF_TOKEN", ""),
    )

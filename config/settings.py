import os
import sys
from pathlib import Path

from dotenv import load_dotenv

_config_dir = Path(__file__).parent
load_dotenv(_config_dir / ".env")

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://litellm-prod.apps.maas.redhatworkshops.io/v1")

QWEN3_API_KEY = os.getenv("QWEN3_API_KEY", "")
QWEN3_MODEL = os.getenv("QWEN3_MODEL", "qwen3-14b")

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-r1-distill-qwen-14b")

LLAMA_SCOUT_API_KEY = os.getenv("LLAMA_SCOUT_API_KEY", "")
LLAMA_SCOUT_MODEL = os.getenv("LLAMA_SCOUT_MODEL", "llama-scout-17b")

EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text-v1-5")

MODELS = {
    QWEN3_MODEL: QWEN3_API_KEY,
    DEEPSEEK_MODEL: DEEPSEEK_API_KEY,
    LLAMA_SCOUT_MODEL: LLAMA_SCOUT_API_KEY,
}

_REQUIRED_SETTINGS = {
    "LLM_BASE_URL": LLM_BASE_URL,
    "QWEN3_API_KEY": QWEN3_API_KEY,
    "DEEPSEEK_API_KEY": DEEPSEEK_API_KEY,
    "LLAMA_SCOUT_API_KEY": LLAMA_SCOUT_API_KEY,
    "EMBEDDING_API_KEY": EMBEDDING_API_KEY,
}


def check_settings() -> list[str]:
    """Return list of missing/empty required settings."""
    return [name for name, val in _REQUIRED_SETTINGS.items() if not val]

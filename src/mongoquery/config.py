"""Settings and paths, read once from the environment (and .env)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
METADATA_DIR = DATA_DIR / "metadata"
ASSETS_DIR = PROJECT_ROOT / "assets"
STYLES_PATH = ASSETS_DIR / "styles.css"
EXAMPLES_DIR = DATA_DIR / "examples"
CACHE_DIR = PROJECT_ROOT / ".cache"

load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    mongo_uri: str
    groq_api_key: str
    db_name: str = "Olist"
    groq_model: str = "openai/gpt-oss-120b"


def get_settings() -> Settings:
    """Build settings from environment variables. Raises if a required one is missing."""
    missing = [k for k in ("MONGODB_CONNECTION_STRING", "GROQ_KEY") if not os.getenv(k)]
    if missing:
        raise RuntimeError(
            f"Missing environment variable(s): {', '.join(missing)}. "
            "Copy .env.example to .env and fill them in."
        )
    return Settings(
        mongo_uri=os.environ["MONGODB_CONNECTION_STRING"],
        groq_api_key=os.environ["GROQ_KEY"],
        db_name=os.getenv("MONGODB_DB_NAME", Settings.db_name),
        groq_model=os.getenv("GROQ_MODEL", Settings.groq_model),
    )

"""Settings read from environment variables (and backend/.env if present)."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def _int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    return int(value) if value else default


@dataclass(frozen=True)
class Settings:
    extension_token: str = field(default_factory=lambda: os.getenv("EXTENSION_TOKEN", ""))

    transcription_provider: str = field(
        default_factory=lambda: os.getenv("TRANSCRIPTION_PROVIDER", "openai").strip().lower()
    )
    transcription_model: str = field(default_factory=lambda: os.getenv("TRANSCRIPTION_MODEL", "").strip())
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    chunk_seconds: int = field(default_factory=lambda: _int("CHUNK_SECONDS", 600))
    chunk_overlap_seconds: int = field(default_factory=lambda: _int("CHUNK_OVERLAP_SECONDS", 5))
    transcription_concurrency: int = field(default_factory=lambda: _int("TRANSCRIPTION_CONCURRENCY", 3))

    anthropic_model: str = field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"))
    anthropic_effort: str = field(default_factory=lambda: os.getenv("ANTHROPIC_EFFORT", "").strip().lower())
    anthropic_fallbacks: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_FALLBACKS", "default").strip().lower()
    )
    max_transcript_chars: int = field(default_factory=lambda: _int("MAX_TRANSCRIPT_CHARS", 1_200_000))
    notes_block_chars: int = field(default_factory=lambda: _int("NOTES_BLOCK_CHARS", 300_000))

    max_upload_mb: int = field(default_factory=lambda: _int("MAX_UPLOAD_MB", 500))
    cors_origins: list[str] = field(
        default_factory=lambda: [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
    )


def get_settings() -> Settings:
    return Settings()

"""Split audio with ffmpeg, transcribe each chunk, then stitch timestamps back together.

ffmpeg is called directly (not through pydub): pydub decodes the whole file into RAM,
which for a 2-hour lecture can exceed 1 GB, too much for a small hosted server.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

from .config import Settings
from .errors import AppError


@dataclass
class Segment:
    start: float
    end: float
    text: str

    def to_dict(self) -> dict:
        return {"start": round(self.start, 2), "end": round(self.end, 2), "text": self.text}


# ---------- Audio helpers ----------

def _require_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise AppError("ffmpeg_missing", "ffmpeg/ffprobe n'est pas installé sur le serveur.", 500)


def probe_duration(path: Path) -> float:
    _require_ffmpeg()
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(json.loads(proc.stdout)["format"]["duration"])
    except (KeyError, ValueError, json.JSONDecodeError):
        raise AppError("invalid_audio", "Fichier audio illisible ou format non supporté.", 400)


def plan_chunks(duration: float, chunk_seconds: int, overlap_seconds: int) -> list[tuple[float, float]]:
    """Return (start, length) pairs covering [0, duration], consecutive chunks overlapping."""
    if duration <= chunk_seconds:
        return [(0.0, duration)]
    step = chunk_seconds - overlap_seconds
    chunks, start = [], 0.0
    while start < duration:
        length = min(chunk_seconds, duration - start)
        chunks.append((start, length))
        if start + length >= duration:
            break
        start += step
    return chunks


def extract_chunk(src: Path, start: float, length: float, dst: Path) -> None:
    """Re-encode a slice as mono 16 kHz MP3 at 32 kbps (~2.4 MB per 10 min, well under API limits)."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(src),
         "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", str(dst)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise AppError("invalid_audio", f"Échec du découpage audio : {proc.stderr.strip()[:200]}", 400)


def merge_chunks(chunk_results: list[tuple[float, list[Segment]]], overlap_seconds: float) -> list[Segment]:
    """Shift each chunk's segments by its offset and drop duplicates in overlap zones.

    The cut between chunk i and i+1 is placed in the middle of their overlap; a segment
    belongs to the chunk where its midpoint falls. Chunk i+1 resumes from the end of the
    last segment kept from chunk i if that is earlier, so a phrase timed slightly
    differently in the two chunks is never dropped from both.
    """
    merged: list[Segment] = []
    for i, (offset, segments) in enumerate(chunk_results):
        lower = float("-inf")
        if i > 0:
            lower = offset + overlap_seconds / 2
            if merged:
                lower = min(lower, merged[-1].end)
        upper = (
            float("inf") if i == len(chunk_results) - 1
            else chunk_results[i + 1][0] + overlap_seconds / 2
        )
        for seg in segments:
            start, end = seg.start + offset, seg.end + offset
            if lower <= (start + end) / 2 < upper and seg.text.strip():
                merged.append(Segment(start, end, seg.text.strip()))
    return merged


# ---------- Providers ----------

class TranscriptionProvider(Protocol):
    def transcribe(self, path: Path, language: str | None) -> list[Segment]:
        """Return segments with timestamps relative to the start of the file."""


class OpenAICompatibleProvider:
    """Works for OpenAI Whisper and Groq (same /audio/transcriptions API)."""

    def __init__(self, name: str, base_url: str, api_key: str, model: str):
        if not api_key:
            raise AppError("config_error", f"Clé API manquante pour le fournisseur '{name}'.", 500)
        self.name, self.base_url, self.api_key, self.model = name, base_url, api_key, model

    def transcribe(self, path: Path, language: str | None) -> list[Segment]:
        data = {"model": self.model, "response_format": "verbose_json",
                "timestamp_granularities[]": "segment"}
        if language:
            data["language"] = language
        try:
            with path.open("rb") as f:
                resp = httpx.post(
                    f"{self.base_url}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    data=data, files={"file": (path.name, f, "audio/mpeg")}, timeout=300,
                )
        except httpx.HTTPError as exc:
            raise AppError("transcription_unreachable",
                           f"Service de transcription injoignable ({self.name}) : {exc}", 502)
        _raise_for_provider_status(self.name, resp)
        payload = resp.json()
        return [Segment(float(s["start"]), float(s["end"]), s.get("text", ""))
                for s in payload.get("segments") or []]


def _raise_for_provider_status(name: str, resp: httpx.Response) -> None:
    if resp.status_code < 400:
        return
    detail = resp.text[:300]
    if resp.status_code in (401, 403):
        raise AppError("transcription_auth", f"Clé API de transcription refusée ({name}).", 502)
    if resp.status_code == 429:
        raise AppError("transcription_quota",
                       f"Quota ou limite de débit atteint chez {name}. Réessaie plus tard ou vérifie ton crédit.", 429)
    if resp.status_code == 413:
        raise AppError("transcription_too_large", "Segment audio trop gros pour l'API de transcription.", 502)
    raise AppError("transcription_failed", f"Erreur de transcription ({name}, HTTP {resp.status_code}) : {detail}", 502)


PROVIDERS = {
    "openai": ("https://api.openai.com/v1", "openai_api_key", "whisper-1"),
    "groq": ("https://api.groq.com/openai/v1", "groq_api_key", "whisper-large-v3-turbo"),
}


def get_provider(settings: Settings) -> TranscriptionProvider:
    name = settings.transcription_provider
    if name not in PROVIDERS:
        raise AppError("config_error", f"TRANSCRIPTION_PROVIDER inconnu : '{name}' (choix : {', '.join(PROVIDERS)}).", 500)
    base_url, key_attr, default_model = PROVIDERS[name]
    return OpenAICompatibleProvider(name, base_url, getattr(settings, key_attr),
                                    settings.transcription_model or default_model)


# ---------- Pipeline ----------

def transcribe_file(path: Path, settings: Settings, language: str | None = None,
                    provider: TranscriptionProvider | None = None) -> dict:
    """Transcribe an audio file of any length. Returns {"text", "segments", "duration"}."""
    provider = provider or get_provider(settings)
    duration = probe_duration(path)
    chunks = plan_chunks(duration, settings.chunk_seconds, settings.chunk_overlap_seconds)

    with tempfile.TemporaryDirectory() as tmp:
        def work(item: tuple[int, tuple[float, float]]) -> tuple[float, list[Segment]]:
            idx, (start, length) = item
            chunk_path = Path(tmp) / f"chunk_{idx:03d}.mp3"
            extract_chunk(path, start, length, chunk_path)
            return start, provider.transcribe(chunk_path, language)

        with ThreadPoolExecutor(max_workers=max(1, settings.transcription_concurrency)) as pool:
            results = list(pool.map(work, enumerate(chunks)))

    segments = merge_chunks(results, settings.chunk_overlap_seconds)
    return {
        "text": " ".join(s.text for s in segments),
        "segments": [s.to_dict() for s in segments],
        "duration": round(duration, 2),
    }

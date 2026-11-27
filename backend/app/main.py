"""FastAPI routes for LectureNotes."""
from __future__ import annotations

import json
import secrets
import shutil
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import notes, transcription
from .config import Settings, get_settings
from .errors import AppError

ALLOWED_SUFFIXES = {".mp3", ".m4a", ".wav", ".webm", ".ogg", ".mp4", ".aac", ".flac", ".opus"}

settings_at_startup = get_settings()
app = FastAPI(title="LectureNotes backend", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"chrome-extension://.*",
    allow_origins=settings_at_startup.cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(AppError)
async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code,
                        content={"error": {"code": exc.code, "message": exc.message}})


def require_token(
    settings: Annotated[Settings, Depends(get_settings)],
    x_extension_token: Annotated[str | None, Header()] = None,
) -> None:
    if not settings.extension_token:
        raise AppError("config_error", "EXTENSION_TOKEN n'est pas configuré sur le serveur.", 500)
    if not x_extension_token or not secrets.compare_digest(x_extension_token, settings.extension_token):
        raise AppError("unauthorized", "Token d'extension invalide ou manquant (voir la page d'options).", 401)


Auth = Depends(require_token)


# ---------- Helpers ----------

def _save_upload(upload: UploadFile, settings: Settings, tmp_dir: str) -> Path:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise AppError("unsupported_format",
                       f"Format '{suffix or '?'}' non supporté. Formats acceptés : {', '.join(sorted(ALLOWED_SUFFIXES))}.", 400)
    dst = Path(tmp_dir) / f"upload{suffix}"
    limit = settings.max_upload_mb * 1024 * 1024
    written = 0
    with dst.open("wb") as out:
        while chunk := upload.file.read(1024 * 1024):
            written += len(chunk)
            if written > limit:
                raise AppError("file_too_large", f"Fichier trop volumineux (max {settings.max_upload_mb} Mo).", 413)
            out.write(chunk)
    if written == 0:
        raise AppError("empty_file", "Le fichier reçu est vide.", 400)
    return dst


def _parse_subjects(raw: str | None) -> list[str]:
    """Accept a JSON array ('["Eco", "Polsci"]') or a comma-separated string."""
    if not raw:
        return []
    try:
        value = json.loads(raw)
        if isinstance(value, list):
            return [str(s).strip() for s in value if str(s).strip()]
    except json.JSONDecodeError:
        pass
    return [s.strip() for s in raw.split(",") if s.strip()]


def _run_transcription(upload: UploadFile, language: str | None, settings: Settings) -> dict:
    tmp_dir = tempfile.mkdtemp(prefix="lecturenotes-")
    try:
        path = _save_upload(upload, settings, tmp_dir)
        return transcription.transcribe_file(path, settings, language or None)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------- Routes ----------

class SegmentIn(BaseModel):
    start: float
    end: float
    text: str


class NotesRequest(BaseModel):
    transcript: str | list[SegmentIn]
    subjects: list[str] = Field(default_factory=list)
    subject: str = "auto"
    notes_language: str | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/transcribe", dependencies=[Auth])
def transcribe(
    settings: Annotated[Settings, Depends(get_settings)],
    file: UploadFile = File(...),
    language: str | None = Form(None),
) -> dict:
    result = _run_transcription(file, language, settings)
    return {"text": result["text"], "segments": result["segments"], "duration": result["duration"]}


@app.post("/notes", dependencies=[Auth])
def make_notes(body: NotesRequest, settings: Annotated[Settings, Depends(get_settings)]) -> dict:
    transcript = body.transcript if isinstance(body.transcript, str) else [s.model_dump() for s in body.transcript]
    return notes.generate_notes(transcript, body.subjects, body.subject or "auto",
                                body.notes_language, settings)


@app.post("/process", dependencies=[Auth])
def process(
    settings: Annotated[Settings, Depends(get_settings)],
    file: UploadFile = File(...),
    language: str | None = Form(None),
    subjects: str | None = Form(None),
    subject: str = Form("auto"),
    notes_language: str | None = Form(None),
) -> dict:
    result = _run_transcription(file, language, settings)
    note = notes.generate_notes(result["segments"], _parse_subjects(subjects), subject or "auto",
                                notes_language, settings)
    return {**result, **note}

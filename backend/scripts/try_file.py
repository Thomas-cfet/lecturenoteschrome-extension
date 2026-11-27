"""Transcribe a local audio file and print the generated notes (no extension needed).

Usage (from backend/):
    python scripts/try_file.py lecture.m4a
    python scripts/try_file.py lecture.m4a --subjects "Economics,Political science" --subject auto
    python scripts/try_file.py lecture.m4a --server http://127.0.0.1:8000   # go through the API
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.errors import AppError  # noqa: E402


def run_local(args: argparse.Namespace, subjects: list[str]) -> dict:
    from app import notes, transcription

    settings = get_settings()
    t0 = time.time()
    print(f"→ Transcription ({settings.transcription_provider})…", file=sys.stderr)
    result = transcription.transcribe_file(Path(args.audio), settings, args.language)
    print(f"  {len(result['segments'])} segments, {result['duration'] / 60:.1f} min d'audio "
          f"({time.time() - t0:.0f} s)", file=sys.stderr)
    t1 = time.time()
    print(f"→ Notes ({settings.anthropic_model})…", file=sys.stderr)
    note = notes.generate_notes(result["segments"], subjects, args.subject, args.notes_language, settings)
    print(f"  terminé ({time.time() - t1:.0f} s)", file=sys.stderr)
    return {**result, **note}


def run_server(args: argparse.Namespace, subjects: list[str]) -> dict:
    import httpx

    token = get_settings().extension_token
    data = {"subject": args.subject, "subjects": json.dumps(subjects)}
    if args.language:
        data["language"] = args.language
    if args.notes_language:
        data["notes_language"] = args.notes_language
    print(f"→ POST {args.server}/process …", file=sys.stderr)
    with open(args.audio, "rb") as f:
        resp = httpx.post(f"{args.server.rstrip('/')}/process", headers={"X-Extension-Token": token},
                          data=data, files={"file": (Path(args.audio).name, f)}, timeout=None)
    if resp.status_code >= 400:
        sys.exit(f"Erreur HTTP {resp.status_code} : {resp.text}")
    return resp.json()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", help="audio file (mp3, m4a, wav, webm…)")
    parser.add_argument("--subjects", default="", help="comma-separated subject list")
    parser.add_argument("--subject", default="auto", help='subject name or "auto"')
    parser.add_argument("--language", help="spoken language code for transcription (e.g. en, fr)")
    parser.add_argument("--notes-language", help="language of the notes (default: same as lecture)")
    parser.add_argument("--server", help="backend URL; if omitted, runs the pipeline in-process")
    parser.add_argument("--out", help="also write the notes to this Markdown file")
    parser.add_argument("--save-transcript", help="write the timestamped transcript (JSON) here")
    args = parser.parse_args()

    if not Path(args.audio).is_file():
        sys.exit(f"Fichier introuvable : {args.audio}")
    subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]

    try:
        result = run_server(args, subjects) if args.server else run_local(args, subjects)
    except AppError as exc:
        sys.exit(f"Erreur [{exc.code}] : {exc.message}")

    print(f"\nMatière : {result.get('subject')}\nTitre   : {result.get('title')}\n", file=sys.stderr)
    print(result["notes_markdown"])
    if args.out:
        Path(args.out).write_text(result["notes_markdown"], encoding="utf-8")
        print(f"\nNotes écrites dans {args.out}", file=sys.stderr)
    if args.save_transcript:
        Path(args.save_transcript).write_text(
            json.dumps({"text": result["text"], "segments": result["segments"]}, ensure_ascii=False, indent=2),
            encoding="utf-8")


if __name__ == "__main__":
    main()

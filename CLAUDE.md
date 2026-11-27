# LectureNotes

Chrome extension (Manifest V3) + FastAPI backend that turns lecture recordings into structured notes
and appends them to the right Google Doc per subject. Built for a UCM student; may be sold later.

## Layout
- `backend/` — Python 3.11+, FastAPI. Holds ALL API keys (`backend/.env`, gitignored).
  - `app/transcription.py` — ffmpeg chunking (10 min, 5 s overlap), OpenAI-compatible provider
    (`openai`, `groq`), timestamp stitching (`merge_chunks`).
  - `app/notes.py` — Claude call (streaming, structured JSON output, server-side fallbacks), note prompt,
    block-summarise-then-merge for very long transcripts.
  - `app/main.py` — routes `/health`, `/transcribe`, `/notes`, `/process`; `X-Extension-Token` auth;
    errors returned as `{"error": {"code", "message"}}` with French user-facing messages.
  - `scripts/try_file.py` — run the pipeline on a local file.
- `extension/` — MV3, plain JS ES modules, no bundler (Phase 2+).

## Conventions
- Code, identifiers, commit messages in English; short comments. User-facing text and explanations in French.
- Never commit `.env` or any key. Prefer a few lines of code over a new dependency.
- ffmpeg is called via subprocess (not pydub) to avoid decoding whole lectures into RAM.
- Tests mock every external API: `cd backend && python -m pytest -q`.

## Status
Work proceeds phase by phase (1 backend, 2 extension file mode, 3 Google Docs export, 4 tab capture,
5 polish/deploy). Stop after each phase for the user's go-ahead.

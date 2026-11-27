"""Turn a timestamped transcript into structured lecture notes with Claude."""
from __future__ import annotations

import json

import anthropic
from pydantic import BaseModel, ValidationError

from .config import Settings
from .errors import AppError

FALLBACK_BETA = "server-side-fallback-2026-07-01"
OTHER_SUBJECT = "Other"


class NotesResult(BaseModel):
    subject: str | None
    title: str
    notes_markdown: str


# ---------- Transcript formatting ----------

def format_timestamp(seconds: float) -> str:
    """[mm:ss]; minutes keep counting past 60 so timestamps stay short and sortable."""
    total = int(seconds)
    return f"{total // 60:02d}:{total % 60:02d}"


def transcript_to_text(transcript: str | list[dict]) -> str:
    if isinstance(transcript, str):
        return transcript.strip()
    return "\n".join(f"[{format_timestamp(s['start'])}] {s['text'].strip()}" for s in transcript)


def split_blocks(text: str, block_chars: int) -> list[str]:
    """Split on line boundaries into blocks of at most ~block_chars."""
    blocks, current, size = [], [], 0
    for line in text.splitlines(keepends=True):
        if current and size + len(line) > block_chars:
            blocks.append("".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line)
    if current:
        blocks.append("".join(current))
    return blocks


# ---------- Prompts ----------

NOTE_RULES = """\
Notes format (Markdown):
- Start with a short title for the lecture (as a level-1 heading) followed by a 3–5 sentence summary.
- Organise the notes by the main parts of the lecture (level-2 headings), in the order they were taught.
- Mix full sentences and lists. Use complete, explanatory sentences for important or difficult \
concepts: definitions, lines of reasoning, how ideas connect. Use bullet points and Markdown tables \
for the rest: lists, comparisons, figures, examples.
- Add the [mm:ss] timestamp of key passages (taken from the transcript) so the student can re-listen.
- Highlight key terms in **bold**, and clearly flag authors, theories, books, articles and other \
references mentioned by the lecturer.
- End with a section titled "Questions à revoir" (translated into the notes language) containing \
3–5 review questions.
- Never invent content. The transcript comes from automatic speech recognition: if a passage is \
inaudible, garbled or ambiguous, say so explicitly (e.g. "⚠️ passage peu clair vers [12:34]") \
instead of guessing. Correct obvious transcription errors only when the meaning is certain."""


def _language_instruction(notes_language: str | None) -> str:
    if notes_language and notes_language.lower() not in ("auto", "same", ""):
        return f"Write the notes in this language: {notes_language}."
    return "Write the notes in the language the lecture was taught in."


def _subject_instruction(subjects: list[str], subject: str) -> str:
    if subject != "auto":
        return f'The lecture belongs to the subject "{subject}". Return it unchanged in "subject".'
    if not subjects:
        return f'Set "subject" to "{OTHER_SUBJECT}".'
    listed = "\n".join(f"- {s}" for s in subjects)
    return (f"Choose the subject this lecture belongs to from this list:\n{listed}\n"
            f'Return it exactly as written. If none fits, return "{OTHER_SUBJECT}".')


def build_system_prompt(subjects: list[str], subject: str, notes_language: str | None) -> str:
    return (
        "You are an expert note-taker helping a university student (liberal arts college) "
        "turn a recorded lecture into clear, faithful study notes.\n\n"
        f"{NOTE_RULES}\n\n{_language_instruction(notes_language)}\n\n"
        f"{_subject_instruction(subjects, subject)}\n\n"
        'Respond with a JSON object: "subject", "title" (short lecture title, no Markdown), '
        'and "notes_markdown" (the full notes).'
    )


def _output_schema(subjects: list[str], subject: str) -> dict:
    subject_schema: dict = {"type": "string"}
    if subject == "auto":
        subject_schema["enum"] = [*subjects, OTHER_SUBJECT]
    return {
        "type": "json_schema",
        "schema": {
            "type": "object",
            "properties": {
                "subject": subject_schema,
                "title": {"type": "string"},
                "notes_markdown": {"type": "string"},
            },
            "required": ["subject", "title", "notes_markdown"],
            "additionalProperties": False,
        },
    }


# ---------- Claude calls ----------

def _call_claude(client: anthropic.Anthropic, settings: Settings, system: str, user: str,
                 output_format: dict | None = None) -> str:
    """Stream one request (long outputs would hit HTTP timeouts otherwise) and return its text."""
    output_config: dict = {}
    if output_format:
        output_config["format"] = output_format
    if settings.anthropic_effort:
        output_config["effort"] = settings.anthropic_effort
    kwargs: dict = {}
    if output_config:
        kwargs["output_config"] = output_config
    if settings.anthropic_fallbacks == "default":
        # If the model declines (safety classifier false positive), the API retries on a fallback model.
        kwargs["betas"] = [FALLBACK_BETA]
        kwargs["fallbacks"] = "default"

    try:
        with client.beta.messages.stream(
            model=settings.anthropic_model,
            max_tokens=64000,
            system=system,
            messages=[{"role": "user", "content": user}],
            **kwargs,
        ) as stream:
            message = stream.get_final_message()
    except anthropic.AuthenticationError:
        raise AppError("anthropic_auth", "Clé API Anthropic invalide (vérifie ANTHROPIC_API_KEY).", 502)
    except anthropic.PermissionDeniedError:
        raise AppError("anthropic_auth", "La clé Anthropic n'a pas accès à ce modèle.", 502)
    except anthropic.NotFoundError:
        raise AppError("anthropic_model", f"Modèle Anthropic introuvable : {settings.anthropic_model}.", 502)
    except anthropic.RateLimitError:
        raise AppError("anthropic_quota", "Limite de débit Anthropic atteinte. Réessaie dans une minute.", 429)
    except anthropic.BadRequestError as exc:
        if "credit" in str(exc.message).lower():
            raise AppError("anthropic_quota", "Crédit Anthropic épuisé : recharge ton compte sur console.anthropic.com.", 402)
        raise AppError("anthropic_bad_request", f"Requête refusée par l'API Anthropic : {exc.message}", 502)
    except anthropic.APIStatusError as exc:
        if exc.status_code in (500, 502, 503, 529):
            raise AppError("anthropic_unavailable", "L'API Anthropic est surchargée ou indisponible. Réessaie plus tard.", 503)
        raise AppError("anthropic_error", f"Erreur API Anthropic (HTTP {exc.status_code}) : {exc.message}", 502)
    except anthropic.APIConnectionError:
        raise AppError("anthropic_unreachable", "Impossible de joindre l'API Anthropic (réseau).", 502)

    if message.stop_reason == "refusal":
        raise AppError("anthropic_refusal", "Claude a refusé de traiter cette transcription.", 422)
    if message.stop_reason == "max_tokens":
        raise AppError("notes_truncated", "Les notes ont dépassé la longueur maximale de réponse.", 502)
    return "".join(block.text for block in message.content if block.type == "text")


def _parse_result(raw: str, subjects: list[str], subject: str) -> NotesResult:
    try:
        result = NotesResult.model_validate(json.loads(raw))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise AppError("notes_invalid", f"Réponse de Claude invalide (JSON attendu) : {exc}", 502)
    if subject != "auto":
        result.subject = subject
    else:
        by_lower = {s.lower(): s for s in subjects}
        result.subject = by_lower.get((result.subject or "").strip().lower())  # None if "Other"/unknown
    if not result.notes_markdown.strip():
        raise AppError("notes_invalid", "Claude a renvoyé des notes vides.", 502)
    return result


def generate_notes(transcript: str | list[dict], subjects: list[str], subject: str,
                   notes_language: str | None, settings: Settings,
                   client: anthropic.Anthropic | None = None) -> dict:
    text = transcript_to_text(transcript)
    if not text:
        raise AppError("empty_transcript", "La transcription est vide (aucune parole détectée ?).", 422)
    client = client or anthropic.Anthropic()
    system = build_system_prompt(subjects, subject, notes_language)
    output_format = _output_schema(subjects, subject)

    if len(text) <= settings.max_transcript_chars:
        raw = _call_claude(client, settings, system,
                           f"Here is the timestamped lecture transcript:\n\n<transcript>\n{text}\n</transcript>",
                           output_format)
        return _parse_result(raw, subjects, subject).model_dump()

    # Very long transcript: detailed notes per block, then one merge pass.
    blocks = split_blocks(text, settings.notes_block_chars)
    partial_system = (
        "You are an expert note-taker. You receive one part of a long lecture transcript. "
        "Write detailed Markdown notes for this part only, keeping the [mm:ss] timestamps of key "
        "passages, key terms, authors and references, and flagging unclear passages. "
        f"Never invent content. {_language_instruction(notes_language)}"
    )
    partials = [
        _call_claude(client, settings, partial_system,
                     f"Part {i}/{len(blocks)} of the transcript:\n\n<transcript>\n{block}\n</transcript>")
        for i, block in enumerate(blocks, 1)
    ]
    joined = "\n\n".join(f"<part index=\"{i}\">\n{p}\n</part>" for i, p in enumerate(partials, 1))
    raw = _call_claude(
        client, settings, system,
        "The lecture was too long to process at once, so it was split into parts and noted part by "
        "part. Merge these partial notes into one coherent set of notes following the format rules. "
        f"Keep the timestamps.\n\n{joined}",
        output_format,
    )
    return _parse_result(raw, subjects, subject).model_dump()

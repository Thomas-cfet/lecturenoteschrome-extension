from dataclasses import replace

import anthropic
import httpx
import pytest

from app import notes
from app.errors import AppError
from tests.conftest import FakeAnthropic

SEGMENTS = [{"start": 0, "end": 4, "text": "Today: supply and demand."},
            {"start": 65.4, "end": 70, "text": "Elasticity is..."}]
GOOD = {"subject": "Economics", "title": "Supply and demand", "notes_markdown": "# Supply and demand\n..."}


def test_format_timestamp():
    assert notes.format_timestamp(0) == "00:00"
    assert notes.format_timestamp(65.4) == "01:05"
    assert notes.format_timestamp(4520) == "75:20"


def test_transcript_to_text_adds_timestamps():
    assert notes.transcript_to_text(SEGMENTS) == "[00:00] Today: supply and demand.\n[01:05] Elasticity is..."


def test_generate_notes_auto_subject(settings):
    client = FakeAnthropic([GOOD])
    out = notes.generate_notes(SEGMENTS, ["Economics", "Political science"], "auto", None, settings, client)
    assert out == GOOD
    call = client.calls[0]
    assert call["model"] == settings.anthropic_model
    assert "[01:05] Elasticity" in call["messages"][0]["content"]
    assert call["output_config"]["format"]["schema"]["properties"]["subject"]["enum"] == \
        ["Economics", "Political science", "Other"]
    assert call["fallbacks"] == "default" and call["betas"] == [notes.FALLBACK_BETA]
    assert "Questions à revoir" in call["system"]


def test_auto_subject_matching_is_case_insensitive_and_other_becomes_none(settings):
    client = FakeAnthropic([{**GOOD, "subject": "economics"}, {**GOOD, "subject": "Other"}])
    assert notes.generate_notes("text", ["Economics"], "auto", None, settings, client)["subject"] == "Economics"
    assert notes.generate_notes("text", ["Economics"], "auto", None, settings, client)["subject"] is None


def test_fixed_subject_is_kept_and_language_passed(settings):
    client = FakeAnthropic([{**GOOD, "subject": "whatever"}])
    out = notes.generate_notes("text", ["Economics"], "Economics", "French", settings, client)
    assert out["subject"] == "Economics"
    assert "French" in client.calls[0]["system"]
    assert "enum" not in client.calls[0]["output_config"]["format"]["schema"]["properties"]["subject"]


def test_fallbacks_off_and_effort(settings):
    client = FakeAnthropic([GOOD])
    s = replace(settings, anthropic_fallbacks="off", anthropic_effort="medium")
    notes.generate_notes("text", [], "auto", None, s, client)
    assert "fallbacks" not in client.calls[0] and "betas" not in client.calls[0]
    assert client.calls[0]["output_config"]["effort"] == "medium"


def test_empty_transcript(settings):
    with pytest.raises(AppError) as exc:
        notes.generate_notes([], [], "auto", None, settings, FakeAnthropic([]))
    assert exc.value.code == "empty_transcript"


@pytest.mark.parametrize("reply,code", [
    ("not json", "notes_invalid"),
    ({"title": "x"}, "notes_invalid"),
    (("refusal", ""), "anthropic_refusal"),
    (("max_tokens", "{"), "notes_truncated"),
])
def test_bad_replies(settings, reply, code):
    with pytest.raises(AppError) as exc:
        notes.generate_notes("text", [], "auto", None, settings, FakeAnthropic([reply]))
    assert exc.value.code == code


def _api_error(cls, status, message="boom"):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls(message, response=httpx.Response(status, request=req), body=None)


@pytest.mark.parametrize("error,code,status", [
    (lambda: _api_error(anthropic.AuthenticationError, 401), "anthropic_auth", 502),
    (lambda: _api_error(anthropic.RateLimitError, 429), "anthropic_quota", 429),
    (lambda: _api_error(anthropic.BadRequestError, 400, "Your credit balance is too low"), "anthropic_quota", 402),
    (lambda: _api_error(anthropic.InternalServerError, 529), "anthropic_unavailable", 503),
    (lambda: anthropic.APIConnectionError(request=httpx.Request("POST", "https://x")), "anthropic_unreachable", 502),
])
def test_api_errors_are_mapped(settings, error, code, status):
    with pytest.raises(AppError) as exc:
        notes.generate_notes("text", [], "auto", None, settings, FakeAnthropic([error()]))
    assert (exc.value.code, exc.value.status_code) == (code, status)


def test_long_transcript_is_summarised_in_blocks_then_merged(settings):
    segments = [{"start": i * 10, "end": i * 10 + 9, "text": "x" * 90} for i in range(30)]
    s = replace(settings, max_transcript_chars=1000, notes_block_chars=1000)
    n_blocks = len(notes.split_blocks(notes.transcript_to_text(segments), 1000))
    assert n_blocks > 1
    client = FakeAnthropic([*(f"partial {i}" for i in range(n_blocks)), GOOD])
    out = notes.generate_notes(segments, ["Economics"], "auto", None, s, client)
    assert out["title"] == GOOD["title"]
    assert len(client.calls) == n_blocks + 1
    assert all("output_config" not in c for c in client.calls[:-1])  # partials are plain Markdown
    assert "partial 0" in client.calls[-1]["messages"][0]["content"]
    assert "format" in client.calls[-1]["output_config"]

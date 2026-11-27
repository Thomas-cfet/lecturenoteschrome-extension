import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import get_settings

HEADERS = {"X-Extension-Token": "test-token"}
TRANSCRIPT = {"text": "hello", "segments": [{"start": 0, "end": 1, "text": "hello"}], "duration": 1.0}
NOTES = {"subject": "Economics", "title": "T", "notes_markdown": "# T"}


@pytest.fixture
def client(settings, monkeypatch):
    main.app.dependency_overrides[get_settings] = lambda: settings
    calls = {}

    def fake_transcribe(path, s, language=None):
        calls["transcribe"] = (path.suffix, path.read_bytes(), language)
        return TRANSCRIPT

    def fake_notes(transcript, subjects, subject, notes_language, s):
        calls["notes"] = (transcript, subjects, subject, notes_language)
        return NOTES

    monkeypatch.setattr(main.transcription, "transcribe_file", fake_transcribe)
    monkeypatch.setattr(main.notes, "generate_notes", fake_notes)
    with TestClient(main.app) as c:
        c.calls = calls
        yield c
    main.app.dependency_overrides.clear()


def test_health_needs_no_token(client):
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("headers", [{}, {"X-Extension-Token": "wrong"}])
def test_token_required(client, headers):
    r = client.post("/notes", json={"transcript": "x"}, headers=headers)
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"


def test_transcribe(client):
    r = client.post("/transcribe", headers=HEADERS, files={"file": ("lec.m4a", b"audio", "audio/mp4")},
                    data={"language": "en"})
    assert r.status_code == 200 and r.json() == TRANSCRIPT
    assert client.calls["transcribe"] == (".m4a", b"audio", "en")


def test_transcribe_rejects_unknown_format(client):
    r = client.post("/transcribe", headers=HEADERS, files={"file": ("notes.pdf", b"x")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_format"


def test_transcribe_rejects_empty_file(client):
    r = client.post("/transcribe", headers=HEADERS, files={"file": ("a.mp3", b"")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "empty_file"


def test_notes_accepts_segments(client):
    body = {"transcript": TRANSCRIPT["segments"], "subjects": ["Economics"], "subject": "auto",
            "notes_language": "French"}
    r = client.post("/notes", headers=HEADERS, json=body)
    assert r.status_code == 200 and r.json() == NOTES
    assert client.calls["notes"] == (TRANSCRIPT["segments"], ["Economics"], "auto", "French")


def test_process_combines_both(client):
    r = client.post("/process", headers=HEADERS, files={"file": ("lec.webm", b"audio")},
                    data={"subjects": '["Economics", "Political science"]', "subject": "auto"})
    assert r.status_code == 200
    assert r.json() == {**TRANSCRIPT, **NOTES}
    assert client.calls["notes"][1] == ["Economics", "Political science"]


def test_process_accepts_comma_separated_subjects(client):
    client.post("/process", headers=HEADERS, files={"file": ("lec.mp3", b"a")}, data={"subjects": "A, B"})
    assert client.calls["notes"][1] == ["A", "B"]


def test_app_error_from_pipeline_is_returned_as_json(client, monkeypatch):
    from app.errors import AppError

    def fail(*a, **k):
        raise AppError("anthropic_quota", "Crédit épuisé", 402)

    monkeypatch.setattr(main.notes, "generate_notes", fail)
    r = client.post("/notes", headers=HEADERS, json={"transcript": "x"})
    assert r.status_code == 402
    assert r.json() == {"error": {"code": "anthropic_quota", "message": "Crédit épuisé"}}

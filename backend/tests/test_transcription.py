import shutil
import subprocess
from dataclasses import replace

import httpx
import pytest

from app import transcription
from app.errors import AppError
from app.transcription import Segment, merge_chunks, plan_chunks

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def test_plan_chunks_short_file_is_single_chunk():
    assert plan_chunks(120, 600, 5) == [(0.0, 120)]


def test_plan_chunks_covers_whole_file_with_overlap():
    chunks = plan_chunks(1500, 600, 5)
    assert chunks == [(0.0, 600), (595.0, 600), (1190.0, 310)]
    assert chunks[-1][0] + chunks[-1][1] == 1500


def test_merge_chunks_shifts_timestamps_and_drops_overlap_duplicates():
    # Chunk 2 starts at 595 s, overlap 5 s → cut at 597.5 s.
    chunk1 = [Segment(0, 4, "Hello"), Segment(590, 596, "end of part one"),
              Segment(597, 600, "duplicated phrase")]
    chunk2 = [Segment(0, 3, "duplicated phrase"), Segment(3, 8, "part two starts")]
    merged = merge_chunks([(0.0, chunk1), (595.0, chunk2)], 5)
    assert [s.text for s in merged] == ["Hello", "end of part one", "duplicated phrase", "part two starts"]
    assert merged[2].start == 595.0  # kept from chunk 2, shifted by its offset
    assert merged[3].start == 598.0


class FakeProvider:
    def __init__(self):
        self.calls = []

    def transcribe(self, path, language):
        self.calls.append(language)
        n = len(self.calls)
        return [Segment(0.5, 3.0, f"chunk{n} a"), Segment(6.0, 9.0, f"chunk{n} b")]


@needs_ffmpeg
def test_transcribe_file_splits_real_audio(tmp_path, settings):
    audio = tmp_path / "tone.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=25",
                    str(audio)], check=True)
    s = replace(settings, chunk_seconds=10, chunk_overlap_seconds=2, transcription_concurrency=2)
    provider = FakeProvider()
    result = transcription.transcribe_file(audio, s, "en", provider=provider)
    assert len(provider.calls) == 3 and provider.calls == ["en"] * 3  # chunks at 0, 8, 16 s
    starts = [seg["start"] for seg in result["segments"]]
    assert starts == sorted(starts)
    assert starts[0] == 0.5 and 16.5 in starts
    assert abs(result["duration"] - 25) < 0.5


@needs_ffmpeg
def test_invalid_audio_raises_clear_error(tmp_path, settings):
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(AppError) as exc:
        transcription.transcribe_file(bad, settings, provider=FakeProvider())
    assert exc.value.code == "invalid_audio"


def _provider():
    return transcription.OpenAICompatibleProvider("openai", "https://api.example", "sk", "whisper-1")


def test_provider_parses_verbose_json(monkeypatch, tmp_path):
    f = tmp_path / "c.mp3"
    f.write_bytes(b"x")
    captured = {}

    def fake_post(url, **kwargs):
        captured.update(url=url, data=kwargs["data"])
        return httpx.Response(200, json={"text": "hi", "segments": [{"start": 1, "end": 2, "text": " hi"}]})

    monkeypatch.setattr(transcription.httpx, "post", fake_post)
    segs = _provider().transcribe(f, "fr")
    assert segs == [Segment(1.0, 2.0, " hi")]
    assert captured["url"].endswith("/audio/transcriptions")
    assert captured["data"]["response_format"] == "verbose_json"
    assert captured["data"]["language"] == "fr"


@pytest.mark.parametrize("status,code", [(401, "transcription_auth"), (429, "transcription_quota"),
                                         (500, "transcription_failed")])
def test_provider_maps_http_errors(monkeypatch, tmp_path, status, code):
    f = tmp_path / "c.mp3"
    f.write_bytes(b"x")
    monkeypatch.setattr(transcription.httpx, "post", lambda url, **kw: httpx.Response(status, text="err"))
    with pytest.raises(AppError) as exc:
        _provider().transcribe(f, None)
    assert exc.value.code == code


def test_provider_unreachable(monkeypatch, tmp_path):
    f = tmp_path / "c.mp3"
    f.write_bytes(b"x")

    def boom(url, **kw):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(transcription.httpx, "post", boom)
    with pytest.raises(AppError) as exc:
        _provider().transcribe(f, None)
    assert exc.value.code == "transcription_unreachable"


def test_get_provider_rejects_unknown_and_missing_key(settings):
    with pytest.raises(AppError):
        transcription.get_provider(replace(settings, transcription_provider="nope"))
    with pytest.raises(AppError):
        transcription.get_provider(replace(settings, transcription_provider="groq", groq_api_key=""))
    p = transcription.get_provider(replace(settings, transcription_provider="groq", groq_api_key="g"))
    assert p.model == "whisper-large-v3-turbo"

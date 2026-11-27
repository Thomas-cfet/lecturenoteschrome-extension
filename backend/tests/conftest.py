import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402


@pytest.fixture
def settings() -> Settings:
    return replace(Settings(), extension_token="test-token", openai_api_key="sk-test",
                   anthropic_fallbacks="default", anthropic_effort="",
                   chunk_seconds=600, chunk_overlap_seconds=5)


class FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


class FakeAnthropic:
    """Mimics client.beta.messages.stream(...); returns queued replies in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, dict):
            reply = json.dumps(reply)
        stop = "end_turn"
        if isinstance(reply, tuple):
            stop, reply = reply
        return FakeStream(SimpleNamespace(
            stop_reason=stop, content=[SimpleNamespace(type="text", text=reply)]))

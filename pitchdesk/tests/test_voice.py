from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from backend import voice
from backend.main import create_app

AUDIO = {"file": ("a.webm", b"audio", "audio/webm;codecs=opus")}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "test-token")
    monkeypatch.setenv("MOCK_AI_MODE", "true")
    with TestClient(create_app(tmp_path), headers={"Authorization": "Bearer test-token"}) as value:
        yield value


def live(client, monkeypatch, provider):
    client.app.state.mode = "live"
    for name in ("OPENAI_API_KEY", "OPENAI_TRANSCRIPTION_MODEL", "OPENAI_TTS_MODEL", "OPENAI_TTS_VOICE"):
        monkeypatch.setenv(name, "test-value")
    monkeypatch.setattr(voice, "OpenAI", lambda **_: provider)


def test_voice_is_unavailable_in_mock_mode(client):
    assert client.post("/api/edunext/voice/transcribe", files=AUDIO).status_code == 503
    assert client.post("/api/edunext/voice/speak", json={"text": "Hello"}).status_code == 503


@pytest.mark.parametrize(("upload", "status"), [
    (("a.exe", b"data", "application/octet-stream"), 415),
    (("a.webm", b"", "audio/webm"), 415),
    (("a.webm", b"0" * 5_000_001, "audio/webm"), 413),
])
def test_invalid_audio_is_rejected(client, upload, status):
    assert client.post("/api/edunext/voice/transcribe", files={"file": upload}).status_code == status


def test_transcription_returns_text(client, monkeypatch):
    provider = MagicMock()
    provider.audio.transcriptions.create.return_value = SimpleNamespace(text="Book a call")
    live(client, monkeypatch, provider)
    assert client.post("/api/edunext/voice/transcribe", files=AUDIO).json() == {"text": "Book a call"}
    assert provider.audio.transcriptions.create.call_args.kwargs["file"][0] == "recording.webm"


def test_speech_returns_mp3(client, monkeypatch):
    provider = MagicMock()
    provider.audio.speech.create.return_value = SimpleNamespace(content=b"mp3")
    live(client, monkeypatch, provider)
    response = client.post("/api/edunext/voice/speak", json={"text": "Hello"})
    assert response.content == b"mp3" and response.headers["content-type"] == "audio/mpeg"

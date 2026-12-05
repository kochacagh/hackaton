import struct
import wave
from pathlib import Path

import pytest


def make_wav(path: Path, seconds=2.0, rate=16000, width=2, channels=1) -> Path:
    frame_count = int(seconds * rate)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(width)
        wav_file.setframerate(rate)
        if width == 2:
            frames = struct.pack("<h", 0) * (frame_count * channels)
        else:
            frames = b"\x00" * (frame_count * width * channels)
        wav_file.writeframes(frames)
    return path


@pytest.fixture
def wav(tmp_path):
    return make_wav(tmp_path / "a.wav")


class FakeResp:
    def __init__(self, status=200, payload=None, text="", headers=None, bad_json=False):
        self.status_code = status
        self._payload = payload
        self.text = text
        self.headers = headers or {}
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return self._payload


class FakeSession:
    """Odtwarza odpowiedzi w kolejności i liczy wywołania HTTP."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def post(self, url, **kwargs):
        self.calls += 1
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

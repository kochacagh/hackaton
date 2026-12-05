import sys
from types import SimpleNamespace

from rehear.models import WordSegment
from rehear.word_asr import LocalWordTranscriber, WORD_ASR_MODEL
from tests.conftest import make_wav


def test_local_word_transcriber_returns_word_timestamps(tmp_path, monkeypatch):
    class FakeModel:
        def __init__(self, model_name, device, compute_type, use_auth_token):
            assert model_name == WORD_ASR_MODEL
            assert device == "cpu"
            assert compute_type == "int8"
            assert use_auth_token == "hf_test_token"

        def transcribe(self, audio_path, **kwargs):
            assert kwargs["language"] == "en"
            assert kwargs["word_timestamps"] is True
            assert kwargs["vad_filter"] is False
            return (
                [
                    SimpleNamespace(
                        words=[
                            SimpleNamespace(
                                start=0.1,
                                end=0.5,
                                word=" hello",
                            ),
                            SimpleNamespace(start=0.5, end=0.6, word="!"),
                        ]
                    )
                ],
                SimpleNamespace(language="en"),
            )

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        SimpleNamespace(WhisperModel=FakeModel),
    )
    path = make_wav(tmp_path / "short.wav", seconds=1.0)

    words = LocalWordTranscriber("hf_test_token").transcribe(
        path, duration=1.0
    )

    assert words == [
        WordSegment(0.1, 0.5, "hello"),
        WordSegment(0.5, 0.6, "!"),
    ]

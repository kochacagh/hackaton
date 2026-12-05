import sys
from types import SimpleNamespace

import pytest

from rehear.diarization import (
    DiarizationError,
    DiarizationResult,
    LocalDiarizer,
    SpeakerTurn,
    assign_speakers,
    assign_speakers_to_words,
    parse_pipeline_output,
)
from rehear.models import ASRResult, Segment, WordSegment
from tests.conftest import make_wav


class FakeAnnotation:
    def __init__(self, turns):
        self.turns = turns

    def __iter__(self):
        return iter(self.turns)


def test_pipeline_output_uses_anonymous_speaker_labels_and_clips_times():
    output = SimpleNamespace(
        speaker_diarization=FakeAnnotation(
            [
                (SimpleNamespace(start=-0.2, end=0.8), "SPEAKER_B"),
                (SimpleNamespace(start=0.5, end=2.5), "SPEAKER_A"),
            ]
        )
    )

    result = parse_pipeline_output(output, duration=2.0)

    assert result.speakers == ["Mówca 1", "Mówca 2"]
    assert result.turns == [
        SpeakerTurn("Mówca 1", 0.0, 0.8),
        SpeakerTurn("Mówca 2", 0.5, 2.0),
    ]


def test_asr_segment_can_be_attributed_to_overlapping_speakers():
    transcript = ASRResult(
        "hello",
        "en",
        0.99,
        [Segment(0.0, 1.0, "hello")],
    )
    diarization = DiarizationResult(
        ["Mówca 1", "Mówca 2"],
        [
            SpeakerTurn("Mówca 1", 0.0, 0.6),
            SpeakerTurn("Mówca 2", 0.45, 1.0),
        ],
    )

    assign_speakers(transcript, diarization)

    assert transcript.segments[0].speakers == ["Mówca 1", "Mówca 2"]


def test_word_timestamps_can_be_attributed_to_overlapping_speakers():
    diarization = DiarizationResult(
        ["Mówca 1", "Mówca 2"],
        [
            SpeakerTurn("Mówca 1", 0.0, 0.6),
            SpeakerTurn("Mówca 2", 0.45, 1.0),
        ],
    )

    words = assign_speakers_to_words(
        [WordSegment(0.5, 0.7, "hello")],
        diarization,
    )

    assert words == [WordSegment(0.5, 0.7, "hello", ["Mówca 1", "Mówca 2"])]


def test_invalid_saved_diarization_is_rejected():
    with pytest.raises(ValueError, match="Nieprawidłowe czasy"):
        DiarizationResult.from_dict(
            {
                "speakers": ["Mówca 1"],
                "turns": [{"speaker": "Mówca 1", "start": 2, "end": 1}],
            }
        )


def test_diarization_result_round_trips_word_speaker_labels():
    result = DiarizationResult(
        ["Mówca 1"],
        [SpeakerTurn("Mówca 1", 0.1, 0.8)],
        [WordSegment(0.2, 0.4, "hello", ["Mówca 1"])],
    )

    assert DiarizationResult.from_dict(result.to_dict()) == result


def test_local_diarizer_requires_hugging_face_token():
    with pytest.raises(DiarizationError, match="REHEAR_HF_TOKEN"):
        LocalDiarizer("").diarize("recording.wav", duration=1.0)


def test_local_diarizer_passes_waveform_in_memory_without_codec(
    tmp_path, monkeypatch
):
    class FakeTensor:
        def __init__(self, shape):
            self.shape = shape

        def reshape(self, rows, channels):
            return FakeTensor((3200, channels))

        def transpose(self, first, second):
            return FakeTensor(tuple(reversed(self.shape)))

        def to(self, dtype):
            return self

        def div_(self, divisor):
            return self

        def contiguous(self):
            return self

    fake_torch = SimpleNamespace(
        int16="int16",
        float32="float32",
        frombuffer=lambda data, dtype: FakeTensor((len(data) // 2,)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakePipeline:
        def __call__(self, audio):
            assert audio["sample_rate"] == 16000
            assert tuple(audio["waveform"].shape) == (1, 3200)
            return SimpleNamespace(
                speaker_diarization=FakeAnnotation(
                    [(SimpleNamespace(start=0.0, end=0.1), "SPEAKER_00")]
                )
            )

    path = make_wav(tmp_path / "short.wav", seconds=0.2)
    diarizer = LocalDiarizer("test-token")
    diarizer._pipeline = FakePipeline()

    result = diarizer.diarize(path, duration=0.2)

    assert result.speakers == ["Mówca 1"]
    assert result.turns == [SpeakerTurn("Mówca 1", 0.0, 0.1)]

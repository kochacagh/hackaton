import json
import os
from pathlib import Path

import pytest

from rehear.audio_utils import sha256_file
from rehear.data_loader import DataError, load_clips, load_questions, read_rttm
from tests.conftest import make_wav


def build(tmp_path, flat=True, bad_sha=False):
    audio_dir = tmp_path if flat else tmp_path / "audio"
    audio_dir.mkdir(exist_ok=True)
    wav_path = make_wav(audio_dir / "c1.wav")
    ground_truth = [
        {
            "id": "c1",
            "audio": "audio/c1.wav",
            "duration_sec": 2.0,
            "sha256": "0" * 64 if bad_sha else sha256_file(wav_path),
            "meeting_id": "M",
            "source_start_sec": 5,
            "artificial_noise_global_snr_db": 12,
            "segments": [
                {"speaker": "A", "start_sec": 0, "end_sec": 1, "text": "hi"}
            ],
            "words": [
                {"speaker": "A", "start_sec": 0, "end_sec": 1, "text": "hi"}
            ],
        }
    ]
    (tmp_path / "ground_truth.json").write_text(json.dumps(ground_truth))
    return tmp_path


@pytest.mark.parametrize("flat", [True, False])
def test_load_clips_both_layouts(tmp_path, flat):
    clips = load_clips(build(tmp_path, flat))
    assert clips[0].id == "c1"
    assert clips[0].noise_snr_db == 12
    assert clips[0].speakers == ["A"]


def test_sha_mismatch(tmp_path):
    with pytest.raises(DataError, match="sha256"):
        load_clips(build(tmp_path, bad_sha=True))


def test_audio_path_cannot_escape_data_directory(tmp_path):
    data_dir = build(tmp_path)
    ground_truth_path = data_dir / "ground_truth.json"
    payload = json.loads(ground_truth_path.read_text())
    payload[0]["audio"] = "../c1.wav"
    ground_truth_path.write_text(json.dumps(payload))
    with pytest.raises(DataError, match="musi być względna"):
        load_clips(data_dir)


def test_missing_gt(tmp_path):
    with pytest.raises(DataError, match="REHEAR.zip"):
        load_clips(tmp_path)


def test_questions_and_rttm(tmp_path):
    (tmp_path / "questions_gt.json").write_text(
        json.dumps(
            [
                {
                    "audio_id": "c1",
                    "question": "q",
                    "answer": "C",
                    "evidence_sec": [0, 6.96],
                }
            ]
        )
    )
    question = load_questions(tmp_path)[0]
    assert question.answer == "C" and question.evidence == (0, 6.96)
    rttm_path = tmp_path / "x.rttm"
    rttm_path.write_text(
        "SPEAKER c1 1 8.2080 0.4660 <NA> <NA> D <NA> <NA>\n"
    )
    segment = read_rttm(rttm_path)[0]
    assert (segment.speaker, segment.start, segment.end) == ("D", 8.208, 8.674)


DATA = Path(os.getenv("REHEAR_DATA_DIR", "data"))


@pytest.mark.skipif(
    not (DATA / "ground_truth.json").exists(), reason="brak danych REHEAR"
)
def test_real_data_consistent_with_rttm():
    clips = load_clips(DATA)
    assert len(clips) == 6
    for clip in clips:
        rttm_path = DATA / "rttm" / f"{clip.id}.rttm"
        if not rttm_path.is_file():
            rttm_path = DATA / f"{clip.id}.rttm"
        rttm_segments = read_rttm(rttm_path)
        assert len(rttm_segments) == len(clip.segments)
        for actual, expected in zip(rttm_segments, clip.segments):
            assert actual.speaker == expected.speaker
            assert abs(actual.start - expected.start) < 1e-3
            assert abs(actual.end - expected.end) < 1e-3

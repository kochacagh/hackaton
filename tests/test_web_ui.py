import json
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pytest

from rehear.asr_client import ASRResponse
from rehear.config import Config
from rehear.diarization import DiarizationResult, SpeakerTurn
from rehear.models import ASRResult, Clip, RefSegment, RefWord, Segment, WordSegment
from rehear.qa import Evidence, QAResult
from rehear.web_ui import RehearHTTPServer
from tests.conftest import make_wav


class FakeAnswerer:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def answer(self, question: str, transcript: ASRResult) -> QAResult:
        return QAResult(
            question=question,
            answer="They can search the archive.",
            confidence="high",
            evidence=(Evidence("S001", 0.25, 1.5, "They can search the archive."),),
            abstained=False,
        )


@pytest.fixture
def ui_server(tmp_path):
    audio_path = make_wav(tmp_path / "sample.wav", seconds=2.0)
    clip = Clip(
        id="sample",
        wav_path=audio_path,
        duration=2.0,
        meeting_id="test",
        source_start_sec=0.0,
        noise_snr_db=None,
        sha256="",
        segments=[RefSegment("A", 0.0, 2.0, "hello")],
        words=[RefWord("A", 0.0, 1.0, "hello")],
    )
    config = Config(
        asr_url="",
        llm_base_url="https://llm.example/v1",
        llm_model="test-model",
        llm_api_key="",
        data_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        out_dir=tmp_path / "outputs",
    )
    asr_path = config.out_dir / "asr" / "sample.json"
    asr_path.parent.mkdir(parents=True)
    asr_path.write_text(
        json.dumps(
            {
                "clip": "sample",
                "asr": {
                    "text": "They can search the archive.",
                    "language": "en",
                    "language_probability": 0.99,
                    "segments": [
                        {
                            "start": 0.25,
                            "end": 1.5,
                            "text": " They can search the archive.",
                        }
                    ],
                    "warnings": [],
                },
            }
        ),
        encoding="utf-8",
    )
    server = RehearHTTPServer(
        ("127.0.0.1", 0),
        config,
        clips=[clip],
        answerer_factory=FakeAnswerer,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", config
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_local_ui_lists_audio_and_returns_cited_answer(ui_server):
    base_url, config = ui_server

    with urlopen(base_url) as response:
        page = response.read().decode("utf-8")
    assert "O co chcesz zapytać?" in page
    assert "audio.currentTime = item.start" in page

    with urlopen(f"{base_url}/api/clips") as response:
        clip_list = json.loads(response.read())
    clips = clip_list["clips"]
    assert clips == [
        {
            "id": "sample",
            "duration_sec": 2.0,
            "audio_url": "/audio/sample",
            "asr_available": True,
            "transcription_status": "complete",
            "transcription_error": None,
            "diarization_status": "not_configured",
            "diarization_error": (
                "Dodaj REHEAR_HF_TOKEN w pliku .env, aby uruchomić "
                "lokalną diarizację."
            ),
            "speakers": [],
            "speaker_turns": [],
            "word_asr_status": "waiting_diarization",
            "word_asr_error": None,
            "speaker_words": [],
        }
    ]
    assert clip_list["errors"] == []

    with urlopen(f"{base_url}/audio/sample") as response:
        assert response.headers["Content-Type"] == "audio/wav"
        assert response.read().startswith(b"RIFF")

    request = Request(
        f"{base_url}/api/ask",
        data=json.dumps(
            {"clip_id": "sample", "question": "What can they do?"}
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request) as response:
        answer = json.loads(response.read())

    assert answer["answer"] == "They can search the archive."
    assert answer["evidence"][0]["start"] == 0.25
    saved_as = Path(answer["saved_as"])
    assert saved_as.parts[0] == "qa"
    assert saved_as.name.startswith("sample_")
    saved_answer = config.out_dir / saved_as
    assert saved_answer.is_file()


def test_local_ui_rejects_unknown_clip(ui_server):
    base_url, _ = ui_server
    request = Request(
        f"{base_url}/api/ask",
        data=json.dumps(
            {"clip_id": "not-a-clip", "question": "What happened?"}
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 404


def test_local_ui_runs_configured_diarization_and_saves_speakers(tmp_path):
    class FakeDiarizer:
        def __init__(self, token):
            assert token == "hf_test_token"

        def diarize(self, wav_path, duration):
            return DiarizationResult(
                ["Mówca 1"],
                [SpeakerTurn("Mówca 1", 0.25, 1.5)],
            )

    class FakeWordTranscriber:
        def __init__(self, token):
            assert token == "hf_test_token"

        def transcribe(self, wav_path, duration):
            return [WordSegment(0.3, 0.5, "They")]

    audio_path = make_wav(tmp_path / "sample.wav", seconds=2.0)
    clip = Clip(
        id="sample",
        wav_path=audio_path,
        duration=2.0,
        meeting_id="test",
        source_start_sec=0.0,
        noise_snr_db=None,
        sha256="test-audio-hash",
        segments=[],
        words=[],
    )
    config = Config(
        asr_url="",
        llm_base_url="https://llm.example/v1",
        llm_model="test-model",
        llm_api_key="",
        data_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        out_dir=tmp_path / "outputs",
        hf_token="hf_test_token",
    )
    asr_path = config.out_dir / "asr" / "sample.json"
    asr_path.parent.mkdir(parents=True)
    asr_path.write_text(
        json.dumps(
            {
                "clip": "sample",
                "audio_sha256": clip.sha256,
                "language_mode": "auto",
                "asr": {
                    "text": "They can search.",
                    "language": "en",
                    "language_probability": 0.99,
                    "segments": [
                        {"start": 0.25, "end": 1.5, "text": "They can search."}
                    ],
                    "warnings": [],
                },
            }
        ),
        encoding="utf-8",
    )
    server = RehearHTTPServer(
        ("127.0.0.1", 0),
        config,
        clips=[clip],
        answerer_factory=FakeAnswerer,
        diarizer_factory=FakeDiarizer,
        word_asr_factory=FakeWordTranscriber,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        deadline = time.monotonic() + 3.0
        clip_status = None
        while time.monotonic() < deadline:
            with urlopen(f"{base_url}/api/clips") as response:
                clip_status = json.loads(response.read())["clips"][0]
            if (
                clip_status["diarization_status"] == "complete"
                and clip_status["word_asr_status"] == "complete"
            ):
                break
            time.sleep(0.02)

        assert clip_status["diarization_status"] == "complete"
        assert clip_status["speakers"] == ["Mówca 1"]
        assert clip_status["speaker_turns"] == [
            {"speaker": "Mówca 1", "start": 0.25, "end": 1.5}
        ]
        assert clip_status["speaker_words"] == [
            {
                "start": 0.3,
                "end": 0.5,
                "text": "They",
                "speakers": ["Mówca 1"],
            }
        ]
        saved_asr = json.loads(asr_path.read_text(encoding="utf-8"))
        assert saved_asr["asr"]["segments"][0]["speakers"] == ["Mówca 1"]
        diarization_path = config.out_dir / "diarization" / "sample.json"
        assert diarization_path.is_file()
        word_asr_path = config.out_dir / "word_asr" / "sample.json"
        assert json.loads(word_asr_path.read_text(encoding="utf-8"))["words"] == [
            {
                "start": 0.3,
                "end": 0.5,
                "text": "They",
                "speakers": ["Mówca 1"],
            }
        ]
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_new_audio_file_is_discovered_and_transcribed(tmp_path):
    class FakeASRClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def transcribe(self, wav_path, language="en", audio_mode="raw"):
            assert language == "auto"
            return ASRResponse(
                result=ASRResult(
                    text="A newly added recording.",
                    language="en",
                    language_probability=0.99,
                    segments=[Segment(0.0, 1.0, "A newly added recording.")],
                ),
                raw={"text": "A newly added recording.", "segments": []},
                cached=False,
                latency_sec=0.01,
                attempts=1,
            )

    data_dir = tmp_path / "data"
    audio_dir = data_dir / "audio"
    audio_dir.mkdir(parents=True)
    (data_dir / "ground_truth.json").write_text("[]", encoding="utf-8")
    output_dir = tmp_path / "outputs"
    config = Config(
        asr_url="http://asr.example/transcribe",
        llm_base_url="",
        llm_model="test-model",
        llm_api_key="",
        data_dir=data_dir,
        cache_dir=tmp_path / "cache",
        out_dir=output_dir,
    )
    server = RehearHTTPServer(
        ("127.0.0.1", 0),
        config,
        answerer_factory=FakeAnswerer,
        asr_client_factory=FakeASRClient,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        make_wav(audio_dir / "EN2002a_30s.wav", seconds=3.0)
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        deadline = time.monotonic() + 3.0
        clip = None
        while time.monotonic() < deadline:
            with urlopen(f"{base_url}/api/clips") as response:
                clips = json.loads(response.read())["clips"]
            clip = next(
                (item for item in clips if item["id"] == "EN2002a_30s"),
                None,
            )
            if clip and clip["transcription_status"] == "complete":
                break
            time.sleep(0.02)

        assert clip is not None
        assert clip["duration_sec"] == 3.0
        assert clip["transcription_status"] == "complete"
        assert clip["asr_available"] is True
        transcript_path = output_dir / "asr" / "EN2002a_30s.json"
        assert json.loads(transcript_path.read_text(encoding="utf-8"))["asr"][
            "text"
        ] == "A newly added recording."
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_upload_endpoint_saves_valid_wav_and_rejects_invalid_audio(tmp_path):
    class FakeASRClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def transcribe(self, wav_path, language="en", audio_mode="raw"):
            assert language == "auto"
            return ASRResponse(
                result=ASRResult(
                    text="Uploaded audio.",
                    language="en",
                    language_probability=0.99,
                    segments=[Segment(0.0, 1.0, "Uploaded audio.")],
                ),
                raw={"text": "Uploaded audio.", "segments": []},
                cached=False,
                latency_sec=0.01,
                attempts=1,
            )

    data_dir = tmp_path / "data"
    (data_dir / "audio").mkdir(parents=True)
    (data_dir / "ground_truth.json").write_text("[]", encoding="utf-8")
    config = Config(
        asr_url="http://asr.example/transcribe",
        llm_base_url="",
        llm_model="test-model",
        llm_api_key="",
        data_dir=data_dir,
        cache_dir=tmp_path / "cache",
        out_dir=tmp_path / "outputs",
    )
    server = RehearHTTPServer(
        ("127.0.0.1", 0),
        config,
        answerer_factory=FakeAnswerer,
        asr_client_factory=FakeASRClient,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        source = make_wav(tmp_path / "My recording.wav", seconds=3.0)
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        request = Request(
            f"{base_url}/api/upload?{urlencode({'filename': source.name})}",
            data=source.read_bytes(),
            headers={"Content-Type": "audio/wav"},
            method="POST",
        )
        with urlopen(request) as response:
            uploaded = json.loads(response.read())

        assert uploaded["id"] == "My_recording"
        destination = data_dir / "audio" / "My_recording.wav"
        assert destination.is_file()
        assert destination.read_bytes().startswith(b"RIFF")
        deadline = time.monotonic() + 3.0
        clip = None
        while time.monotonic() < deadline:
            with urlopen(f"{base_url}/api/clips") as response:
                clips = json.loads(response.read())["clips"]
            clip = next(
                (item for item in clips if item["id"] == "My_recording"),
                None,
            )
            if clip and clip["transcription_status"] == "complete":
                break
            time.sleep(0.02)
        assert clip is not None
        assert clip["asr_available"] is True
        transcript = json.loads(
            (config.out_dir / "asr" / "My_recording.json").read_text(
                encoding="utf-8"
            )
        )
        assert transcript["asr"]["text"] == "Uploaded audio."

        invalid_request = Request(
            f"{base_url}/api/upload?filename=bad.wav",
            data=b"not a wav file",
            headers={"Content-Type": "audio/wav"},
            method="POST",
        )
        with pytest.raises(HTTPError) as error:
            urlopen(invalid_request)
        assert error.value.code == 400
        assert not (data_dir / "audio" / "bad.wav").exists()
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_unsupported_audio_language_is_reported_and_cannot_be_queried(tmp_path):
    class PolishASRClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def transcribe(self, wav_path, language="en", audio_mode="raw"):
            assert language == "auto"
            return ASRResponse(
                result=ASRResult(
                    text="To jest nagranie po polsku.",
                    language="pl",
                    language_probability=0.99,
                    segments=[Segment(0.0, 1.0, "To jest nagranie po polsku.")],
                ),
                raw={"text": "To jest nagranie po polsku.", "segments": []},
                cached=False,
                latency_sec=0.01,
                attempts=1,
            )

    data_dir = tmp_path / "data"
    audio_dir = data_dir / "audio"
    audio_dir.mkdir(parents=True)
    (data_dir / "ground_truth.json").write_text("[]", encoding="utf-8")
    config = Config(
        asr_url="http://asr.example/transcribe",
        llm_base_url="",
        llm_model="test-model",
        llm_api_key="",
        data_dir=data_dir,
        cache_dir=tmp_path / "cache",
        out_dir=tmp_path / "outputs",
    )
    server = RehearHTTPServer(
        ("127.0.0.1", 0),
        config,
        answerer_factory=FakeAnswerer,
        asr_client_factory=PolishASRClient,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        make_wav(audio_dir / "polish_recording.wav", seconds=3.0)
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        deadline = time.monotonic() + 3.0
        clip = None
        while time.monotonic() < deadline:
            with urlopen(f"{base_url}/api/clips") as response:
                clips = json.loads(response.read())["clips"]
            clip = next(
                (item for item in clips if item["id"] == "polish_recording"),
                None,
            )
            if clip and clip["transcription_status"] == "unsupported_language":
                break
            time.sleep(0.02)

        assert clip is not None
        assert clip["asr_available"] is False
        assert "pl" in clip["transcription_error"]
        assert "angielski" in clip["transcription_error"]

        request = Request(
            f"{base_url}/api/ask",
            data=json.dumps(
                {"clip_id": "polish_recording", "question": "What was said?"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as error:
            urlopen(request)
        assert error.value.code == 409
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

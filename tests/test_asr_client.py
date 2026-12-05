import pytest
import requests

from rehear.asr_client import ASRClient, ASRError, parse_asr_response
from rehear.audio_utils import AudioError
from tests.conftest import FakeResp, FakeSession, make_wav

OK = {
    "text": "hello world",
    "language": "en",
    "language_probability": 0.99,
    "segments": [{"id": 1, "start": 0.0, "end": 1.5, "text": " hello world"}],
}


def client(tmp_path, responses, retries=3):
    session = FakeSession(responses)
    sleeps = []
    asr_client = ASRClient(
        "http://x",
        tmp_path / "cache",
        max_retries=retries,
        session=session,
        sleep=sleeps.append,
    )
    return asr_client, session, sleeps


def test_success_and_cache_hit(tmp_path, wav):
    asr_client, session, _ = client(tmp_path, [FakeResp(200, OK)])
    first = asr_client.transcribe(wav)
    second = asr_client.transcribe(wav)
    assert (first.cached, second.cached, session.calls) == (False, True, 1)
    assert second.result.text == "hello world" and second.latency_sec is not None


def test_cache_key_depends_on_params(tmp_path, wav):
    asr_client, session, _ = client(
        tmp_path, [FakeResp(200, OK), FakeResp(200, OK)]
    )
    asr_client.transcribe(wav, language="en")
    asr_client.transcribe(wav, language="auto")
    assert session.calls == 2


def test_retry_on_503_then_ok(tmp_path, wav):
    asr_client, session, sleeps = client(
        tmp_path,
        [FakeResp(503, text="busy"), FakeResp(429), FakeResp(200, OK)],
    )
    result = asr_client.transcribe(wav)
    assert result.attempts == 3 and len(sleeps) == 2


def test_network_error_retried(tmp_path, wav):
    asr_client, _, _ = client(
        tmp_path, [requests.Timeout("t"), FakeResp(200, OK)]
    )
    assert asr_client.transcribe(wav).attempts == 2


def test_gives_up_after_retries_and_does_not_cache(tmp_path, wav):
    asr_client, _, _ = client(tmp_path, [FakeResp(503)] * 3, retries=2)
    with pytest.raises(ASRError, match="3 próbach"):
        asr_client.transcribe(wav)
    assert not list((tmp_path / "cache").rglob("*.json"))


def test_400_not_retried(tmp_path, wav):
    asr_client, session, sleeps = client(
        tmp_path, [FakeResp(400, text="bad")]
    )
    with pytest.raises(ASRError, match="HTTP 400"):
        asr_client.transcribe(wav)
    assert session.calls == 1 and not sleeps


def test_bad_payload_not_cached(tmp_path, wav):
    asr_client, _, _ = client(tmp_path, [FakeResp(200, {"oops": 1})])
    with pytest.raises(ASRError):
        asr_client.transcribe(wav)
    assert not list((tmp_path / "cache").rglob("*.json"))


def test_corrupt_cache_refetched(tmp_path, wav):
    asr_client, session, _ = client(
        tmp_path, [FakeResp(200, OK), FakeResp(200, OK)]
    )
    asr_client.transcribe(wav)
    next((tmp_path / "cache").rglob("*.json")).write_text("{broken")
    assert asr_client.transcribe(wav).cached is False and session.calls == 2


def test_invalid_audio_rejected_before_api(tmp_path):
    bad_audio = make_wav(tmp_path / "b.wav", seconds=121)
    asr_client, session, _ = client(tmp_path, [])
    with pytest.raises(AudioError):
        asr_client.transcribe(bad_audio)
    assert session.calls == 0


def test_parse_clamps_and_warns_on_empty():
    raw = {
        "text": "",
        "reason": "no_speech",
        "segments": [{"start": 0, "end": 99, "text": "x"}],
    }
    result = parse_asr_response(raw, duration=60.0)
    assert result.segments[0].end == 60.0
    assert any("przyci" in warning for warning in result.warnings)
    assert any("pusty" in warning for warning in result.warnings)


def test_retry_after_header_is_respected(tmp_path, wav):
    asr_client, _, sleeps = client(
        tmp_path,
        [FakeResp(429, headers={"Retry-After": "3"}), FakeResp(200, OK)],
    )
    assert asr_client.transcribe(wav).attempts == 2
    assert sleeps == [3.0]

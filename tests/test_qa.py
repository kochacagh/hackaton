import json

import pytest

from rehear.models import ASRResult, Segment
from rehear.qa import ABSTENTION, SPEAKER_ABSTENTION, GroundedQAClient, QAError


def transcript():
    return ASRResult(
        text="They can search the archive.",
        language="en",
        language_probability=0.99,
        segments=[
            Segment(1.25, 3.5, " They can search the archive."),
            Segment(4.0, 5.0, " It is empty."),
        ],
    )


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def post(self, url, **kwargs):
        self.url = url
        self.kwargs = kwargs
        return self.response


def response_with_content(content):
    return FakeResponse(
        payload={"choices": [{"message": {"content": content}}]}
    )


def test_answer_uses_known_segment_times_as_evidence():
    session = FakeSession(
        response_with_content(
            json.dumps(
                {
                    "answer": "They can search the archive.",
                    "evidence_ids": ["S001"],
                    "confidence": "high",
                }
            )
        )
    )
    client = GroundedQAClient(
        "https://llm.example/v1",
        "model-a",
        api_key="test-key",
        session=session,
    )

    answer = client.answer("What can they do?", transcript())

    assert answer.answer == "They can search the archive."
    assert answer.evidence[0].segment_id == "S001"
    assert (answer.evidence[0].start, answer.evidence[0].end) == (1.25, 3.5)
    assert session.url == "https://llm.example/v1/chat/completions"
    assert session.kwargs["headers"]["Authorization"] == "Bearer test-key"
    sent_transcript = json.loads(session.kwargs["json"]["messages"][1]["content"])
    assert sent_transcript["transcript"][0]["id"] == "S001"


def test_unknown_evidence_id_is_rejected():
    session = FakeSession(
        response_with_content(
            json.dumps(
                {
                    "answer": "They said something.",
                    "evidence_ids": ["S999"],
                    "confidence": "medium",
                }
            )
        )
    )
    client = GroundedQAClient("https://llm.example/v1", "model-a", session=session)

    with pytest.raises(QAError, match="nieistniejące"):
        client.answer("What did they say?", transcript())


def test_model_can_abstain_without_fabricated_evidence():
    session = FakeSession(
        response_with_content(
            json.dumps(
                {
                    "answer": "INSUFFICIENT_EVIDENCE",
                    "evidence_ids": [],
                    "confidence": "low",
                }
            )
        )
    )
    client = GroundedQAClient("https://llm.example/v1", "model-a", session=session)

    answer = client.answer("What can be concluded?", transcript())

    assert answer.abstained
    assert answer.answer == ABSTENTION
    assert answer.evidence == ()


def test_empty_transcript_abstains_without_calling_api():
    session = FakeSession(None)
    client = GroundedQAClient("https://llm.example/v1", "model-a", session=session)
    empty = ASRResult("", None, None, [])

    answer = client.answer("What happened?", empty)

    assert answer.abstained
    assert session.kwargs is None


def test_speaker_identity_question_abstains_without_calling_api():
    session = FakeSession(None)
    client = GroundedQAClient("https://llm.example/v1", "model-a", session=session)

    answer = client.answer("Who says the menu has a search?", transcript())

    assert answer.abstained
    assert answer.answer == SPEAKER_ABSTENTION
    assert answer.reason == "speaker_attribution_unavailable"
    assert session.kwargs is None


def test_polish_speaker_identity_question_abstains():
    session = FakeSession(None)
    client = GroundedQAClient("https://llm.example/v1", "model-a", session=session)

    answer = client.answer("Kto zaproponował to rozwiązanie?", transcript())

    assert answer.abstained
    assert answer.reason == "speaker_attribution_unavailable"
    assert session.kwargs is None


def test_speaker_question_uses_anonymous_diarization_labels():
    diarized = transcript()
    diarized.segments[0].speakers = ["Mówca 1"]
    session = FakeSession(
        response_with_content(
            json.dumps(
                {
                    "answer": "Mówca 1.",
                    "evidence_ids": ["S001"],
                    "confidence": "medium",
                },
                ensure_ascii=False,
            )
        )
    )
    client = GroundedQAClient("https://llm.example/v1", "model-a", session=session)

    answer = client.answer("Who says they can search?", diarized)

    sent_transcript = json.loads(session.kwargs["json"]["messages"][1]["content"])
    assert sent_transcript["transcript"][0]["speaker_ids"] == ["Mówca 1"]
    assert answer.evidence[0].speakers == ("Mówca 1",)


def test_http_error_is_reported():
    session = FakeSession(FakeResponse(status_code=503, text="unavailable"))
    client = GroundedQAClient("https://llm.example/v1", "model-a", session=session)

    with pytest.raises(QAError, match="HTTP 503"):
        client.answer("What happened?", transcript())


def test_bad_llm_json_is_reported():
    session = FakeSession(response_with_content("not-json"))
    client = GroundedQAClient("https://llm.example/v1", "model-a", session=session)

    with pytest.raises(QAError, match="poprawnego JSON"):
        client.answer("What happened?", transcript())

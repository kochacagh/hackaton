from rehear.metrics import normalize, overlap_seconds, wer
from rehear.models import RefSegment


def test_normalize():
    assert normalize("Um, the I_D_ -- air-conditioners!") == "the id air conditioners"


def test_wer_basic():
    assert wer("a b c d", "a b c d") == 0.0
    assert wer("a b c d", "a x c d") == 0.25
    assert wer("", "anything") is None
    assert wer("a b", "") == 1.0


def test_overlap():
    segments = [
        RefSegment("A", 0, 10, ""),
        RefSegment("B", 5, 8, ""),
        RefSegment("C", 7, 12, ""),
    ]
    assert overlap_seconds(segments) == 5.0


def test_overlap_handles_touching_intervals():
    segments = [
        RefSegment("A", 0, 1, ""),
        RefSegment("B", 1, 2, ""),
    ]
    assert overlap_seconds(segments) == 0.0

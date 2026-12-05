"""Metryki bazowe: normalizacja tekstu, WER i overlap anotacji."""
from __future__ import annotations

import re

import jiwer

from .models import Clip, RefSegment

FILLERS = {"um", "uh", "uhm", "umm", "er", "erm", "hmm", "mm", "mmm", "mhm", "m"}


def normalize(text: str, drop_fillers: bool = True) -> str:
    normalized = text.lower().replace("_", "").replace("-", " ")
    normalized = re.sub(r"[^a-z0-9' ]+", " ", normalized)
    words = normalized.split()
    if drop_fillers:
        words = [word for word in words if word not in FILLERS]
    return " ".join(words)


def reference_text(clip: Clip) -> str:
    """Łączy słowa mówców wg czasu; overlap ogranicza dokładność jednokanałowego WER."""
    words = sorted(clip.words, key=lambda word: (word.start, word.end))
    return " ".join(word.text for word in words)


def wer(reference: str, hypothesis: str, drop_fillers: bool = True) -> float | None:
    reference_normalized = normalize(reference, drop_fillers)
    hypothesis_normalized = normalize(hypothesis, drop_fillers)
    if not reference_normalized:
        return None
    return float(jiwer.wer(reference_normalized, hypothesis_normalized or ""))


def overlap_seconds(segments: list[RefSegment]) -> float:
    """Łączny czas, w którym według anotacji mówią co najmniej dwie osoby."""
    events = sorted(
        [(segment.start, 1) for segment in segments if segment.end > segment.start]
        + [(segment.end, -1) for segment in segments if segment.end > segment.start]
    )
    active = 0
    previous = 0.0
    total = 0.0
    for timestamp, change in events:
        if active >= 2:
            total += timestamp - previous
        active += change
        previous = timestamp
    return total

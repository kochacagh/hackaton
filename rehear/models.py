"""Wspólne struktury danych dla ASR i anotacji REHEAR."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Segment:
    """Segment ASR z opcjonalnymi anonimowymi etykietami mówców."""

    start: float
    end: float
    text: str
    speakers: list[str] = field(default_factory=list)


@dataclass
class WordSegment:
    start: float
    end: float
    text: str
    speakers: list[str] = field(default_factory=list)


@dataclass
class ASRResult:
    text: str
    language: Optional[str]
    language_probability: Optional[float]
    segments: list[Segment]
    reason: Optional[str] = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RefSegment:
    """Segment referencyjny; etykieta mówcy jest lokalna dla spotkania."""

    speaker: str
    start: float
    end: float
    text: str


@dataclass
class RefWord:
    speaker: str
    start: float
    end: float
    text: str


@dataclass
class Clip:
    id: str
    wav_path: Path
    duration: float
    meeting_id: str
    source_start_sec: float
    noise_snr_db: Optional[float]
    sha256: str
    segments: list[RefSegment]
    words: list[RefWord]

    @property
    def speakers(self) -> list[str]:
        return sorted({segment.speaker for segment in self.segments})


@dataclass
class Question:
    audio_id: str
    question: str
    answer: Optional[str] = None
    evidence: Optional[tuple[float, float]] = None

"""Lokalna diarizacja mówców przez pyannote.audio."""
from __future__ import annotations

import math
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .models import ASRResult, WordSegment

DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"


class DiarizationError(RuntimeError):
    """Błąd konfiguracji lub uruchomienia diarizacji."""


@dataclass(frozen=True)
class SpeakerTurn:
    speaker: str
    start: float
    end: float


@dataclass(frozen=True)
class DiarizationResult:
    speakers: list[str]
    turns: list[SpeakerTurn]
    words: list[WordSegment] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: object) -> DiarizationResult:
        if not isinstance(payload, dict):
            raise ValueError("Wynik diarizacji musi być obiektem JSON.")
        raw_speakers = payload.get("speakers")
        raw_turns = payload.get("turns")
        raw_words = payload.get("words", [])
        if (
            not isinstance(raw_speakers, list)
            or any(
                not isinstance(speaker, str) or not speaker.strip()
                for speaker in raw_speakers
            )
            or not isinstance(raw_turns, list)
            or not isinstance(raw_words, list)
        ):
            raise ValueError("Nieprawidłowa lista mówców lub segmentów diarizacji.")

        turns = []
        for item in raw_turns:
            if not isinstance(item, dict) or not isinstance(item.get("speaker"), str):
                raise ValueError("Nieprawidłowy segment diarizacji.")
            try:
                start = float(item["start"])
                end = float(item["end"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("Nieprawidłowe czasy segmentu diarizacji.") from error
            if (
                not math.isfinite(start)
                or not math.isfinite(end)
                or start < 0
                or end <= start
            ):
                raise ValueError("Nieprawidłowe czasy segmentu diarizacji.")
            if item["speaker"] not in raw_speakers:
                raise ValueError("Segment odwołuje się do nieznanego mówcy.")
            turns.append(SpeakerTurn(item["speaker"], start, end))

        words = []
        for item in raw_words:
            if not isinstance(item, dict):
                raise ValueError("Nieprawidłowe słowo w diarizacji.")
            try:
                start = float(item["start"])
                end = float(item["end"])
                text = item["text"]
                word_speakers = item.get("speakers", [])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("Nieprawidłowe dane słowa w diarizacji.") from error
            if (
                not math.isfinite(start)
                or not math.isfinite(end)
                or start < 0
                or end <= start
                or not isinstance(text, str)
                or not text.strip()
                or not isinstance(word_speakers, list)
                or any(
                    not isinstance(speaker, str) or speaker not in raw_speakers
                    for speaker in word_speakers
                )
            ):
                raise ValueError("Nieprawidłowe dane słowa w diarizacji.")
            words.append(WordSegment(start, end, text, list(word_speakers)))
        return cls(list(raw_speakers), turns, words)


def parse_pipeline_output(output: object, duration: float) -> DiarizationResult:
    if not math.isfinite(duration) or duration <= 0:
        raise DiarizationError("Czas nagrania musi być większy od zera.")
    annotation = getattr(output, "speaker_diarization", None)
    if annotation is None:
        raise DiarizationError("Model nie zwrócił diarizacji mówców.")

    raw_turns = []
    for turn, speaker in annotation:
        start = max(0.0, float(turn.start))
        end = min(duration, float(turn.end))
        if not math.isfinite(start) or not math.isfinite(end):
            raise DiarizationError("Model zwrócił nieprawidłowy czas segmentu.")
        if end > start:
            raw_turns.append((start, end, str(speaker)))

    raw_turns.sort(key=lambda item: (item[0], item[1], item[2]))
    speaker_names: dict[str, str] = {}
    turns = []
    for start, end, raw_speaker in raw_turns:
        if raw_speaker not in speaker_names:
            speaker_names[raw_speaker] = f"Mówca {len(speaker_names) + 1}"
        turns.append(SpeakerTurn(speaker_names[raw_speaker], start, end))
    return DiarizationResult(list(speaker_names.values()), turns)


def assign_speakers(transcript: ASRResult, diarization: DiarizationResult) -> None:
    for segment in transcript.segments:
        duration = segment.end - segment.start
        minimum_overlap = min(0.08, max(0.01, duration * 0.1))
        overlaps: dict[str, float] = {}
        for turn in diarization.turns:
            overlap = max(
                0.0,
                min(segment.end, turn.end) - max(segment.start, turn.start),
            )
            if overlap:
                overlaps[turn.speaker] = overlaps.get(turn.speaker, 0.0) + overlap
        segment.speakers = [
            speaker
            for speaker in diarization.speakers
            if overlaps.get(speaker, 0.0) >= minimum_overlap
        ]


def assign_speakers_to_words(
    words: list[WordSegment],
    diarization: DiarizationResult,
) -> list[WordSegment]:
    attributed_words = []
    for word in words:
        duration = word.end - word.start
        minimum_overlap = min(0.08, max(0.01, duration * 0.2))
        overlaps: dict[str, float] = {}
        for turn in diarization.turns:
            overlap = max(
                0.0,
                min(word.end, turn.end) - max(word.start, turn.start),
            )
            if overlap:
                overlaps[turn.speaker] = overlaps.get(turn.speaker, 0.0) + overlap
        speakers = [
            speaker
            for speaker in diarization.speakers
            if overlaps.get(speaker, 0.0) >= minimum_overlap
        ]
        attributed_words.append(
            WordSegment(word.start, word.end, word.text, speakers)
        )
    return attributed_words


class LocalDiarizer:
    def __init__(self, token: str):
        self.token = token.strip()
        self._pipeline = None

    def diarize(self, audio_path: Path, duration: float) -> DiarizationResult:
        if not self.token:
            raise DiarizationError(
                "Dodaj token Hugging Face do REHEAR_HF_TOKEN w pliku .env."
            )
        if self._pipeline is None:
            try:
                from pyannote.audio import Pipeline
            except ImportError as error:
                raise DiarizationError(
                    "Brak pyannote.audio. Zainstaluj zależności z requirements.txt."
                ) from error
            self._pipeline = Pipeline.from_pretrained(
                DIARIZATION_MODEL,
                token=self.token,
            )
            if self._pipeline is None:
                raise DiarizationError("Nie udało się załadować modelu diarizacji.")

        try:
            with wave.open(str(audio_path), "rb") as wav_file:
                if wav_file.getcomptype() != "NONE" or wav_file.getsampwidth() != 2:
                    raise DiarizationError("Diarizacja wymaga WAV PCM 16-bit.")
                channels = wav_file.getnchannels()
                sample_rate = wav_file.getframerate()
                frames = wav_file.readframes(wav_file.getnframes())
        except (OSError, wave.Error, EOFError) as error:
            raise DiarizationError(f"Nie można wczytać WAV: {error}") from error
        if not frames:
            raise DiarizationError("Plik WAV nie zawiera próbek audio.")
        if channels < 1 or sample_rate < 1:
            raise DiarizationError("Plik WAV ma nieprawidłowe parametry audio.")

        try:
            import torch
        except ImportError as error:
            raise DiarizationError("Brak PyTorch wymaganego przez pyannote.audio.") from error

        waveform = torch.frombuffer(bytearray(frames), dtype=torch.int16)
        waveform = (
            waveform.reshape(-1, channels)
            .transpose(0, 1)
            .to(dtype=torch.float32)
            .div_(32768.0)
            .contiguous()
        )
        output = self._pipeline(
            {"waveform": waveform, "sample_rate": sample_rate}
        )
        return parse_pipeline_output(output, duration)

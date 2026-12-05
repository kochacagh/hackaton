"""Lokalne rozpoznawanie angielskich słów ze znacznikami czasu."""
from __future__ import annotations

import math
from pathlib import Path

from .models import WordSegment

WORD_ASR_MODEL = "small.en"


class WordASRError(RuntimeError):
    """Błąd lokalnego rozpoznawania słów."""


class LocalWordTranscriber:
    def __init__(self, token: str = "", model_name: str = WORD_ASR_MODEL):
        self.model_name = model_name
        self.token = token.strip()
        self._model = None

    def transcribe(self, audio_path: Path, duration: float) -> list[WordSegment]:
        if not math.isfinite(duration) or duration <= 0:
            raise WordASRError("Czas nagrania musi być większy od zera.")
        if not audio_path.is_file():
            raise WordASRError(f"Nie znaleziono pliku WAV: {audio_path}")
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as error:
                raise WordASRError(
                    "Brak faster-whisper. Zainstaluj zależności z requirements.txt."
                ) from error
            try:
                self._model = WhisperModel(
                    self.model_name,
                    device="cpu",
                    compute_type="int8",
                    use_auth_token=self.token or None,
                )
            except (OSError, RuntimeError, ValueError) as error:
                raise WordASRError(
                    f"Nie można załadować lokalnego modelu {self.model_name}: {error}"
                ) from error

        words = []
        try:
            segments, _ = self._model.transcribe(
                str(audio_path),
                language="en",
                word_timestamps=True,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            for segment in segments:
                for word in segment.words or []:
                    text = word.word.strip()
                    start = float(word.start)
                    end = float(word.end)
                    if not text:
                        continue
                    if not math.isfinite(start) or not math.isfinite(end):
                        raise WordASRError(
                            "Lokalny ASR zwrócił nieprawidłowy czas słowa."
                        )
                    start = max(0.0, start)
                    end = min(duration, end)
                    if end > start:
                        words.append(WordSegment(start, end, text))
        except WordASRError:
            raise
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            raise WordASRError(f"Lokalny ASR słów nie powiódł się: {error}") from error
        return words

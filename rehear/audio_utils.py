"""Walidacja WAV, hashowanie plików i korekta czasów segmentów."""
from __future__ import annotations

import hashlib
import wave
from dataclasses import dataclass
from pathlib import Path

from .models import Segment

MAX_DURATION_SEC = 120.0
MAX_FILE_BYTES = 16 * 1024 * 1024


class AudioError(ValueError):
    """Nieobsługiwany lub nieprawidłowy plik audio."""

 
@dataclass(frozen=True)
class WavInfo:
    channels: int
    sample_rate: int
    sample_width_bits: int
    duration_sec: float
    size_bytes: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as audio_file:
        for chunk in iter(lambda: audio_file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wav_info(path: Path) -> WavInfo:
    path = Path(path)
    try:
        with wave.open(str(path), "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            return WavInfo(
                channels=wav_file.getnchannels(),
                sample_rate=sample_rate,
                sample_width_bits=wav_file.getsampwidth() * 8,
                duration_sec=wav_file.getnframes() / sample_rate,
                size_bytes=path.stat().st_size,
            )
    except (OSError, wave.Error, EOFError, ZeroDivisionError) as error:
        raise AudioError(f"{path.name}: nie jest poprawnym WAV PCM ({error})") from error


def validate_for_asr(path: Path) -> WavInfo:
    """Waliduje PCM16, 8–48 kHz, maks. 120 s i maks. 16 MiB."""
    info = wav_info(Path(path))
    problems = []
    if info.sample_width_bits != 16:
        problems.append(f"wymagane PCM 16-bit, jest {info.sample_width_bits}-bit")
    if not 8000 <= info.sample_rate <= 48000:
        problems.append(f"częstotliwość {info.sample_rate} Hz poza 8-48 kHz")
    if info.duration_sec > MAX_DURATION_SEC:
        problems.append(f"długość {info.duration_sec:.1f}s > {MAX_DURATION_SEC:.0f}s")
    if info.size_bytes > MAX_FILE_BYTES:
        problems.append(f"rozmiar {info.size_bytes} B > 16 MiB")
    if problems:
        raise AudioError(f"{Path(path).name}: " + "; ".join(problems))
    return info


def clamp_segments(
    segments: list[Segment], duration: float
) -> tuple[list[Segment], list[str]]:
    """Przycina segmenty do [0, duration], odrzucając te poza nagraniem."""
    output = []
    warnings = []
    for index, segment in enumerate(segments):
        start = max(0.0, segment.start)
        end = min(duration, segment.end)
        if end <= start:
            warnings.append(
                f"segment {index} ({segment.start:.2f}-{segment.end:.2f}) "
                "poza nagraniem - odrzucony"
            )
            continue
        if (start, end) != (segment.start, segment.end):
            warnings.append(
                f"segment {index}: czas przycięty "
                f"{segment.start:.2f}-{segment.end:.2f} -> {start:.2f}-{end:.2f}"
            )
        output.append(Segment(start, end, segment.text))
    return output, warnings

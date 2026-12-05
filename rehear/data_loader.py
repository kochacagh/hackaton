"""Wczytywanie danych, anotacji i pytań ze zbioru REHEAR."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from .audio_utils import sha256_file
from .models import Clip, Question, RefSegment, RefWord


class DataError(RuntimeError):
    """Brakujące lub niespójne dane wejściowe."""


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise DataError(f"Nie można odczytać {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise DataError(f"Nieprawidłowy JSON w {path}: {error}") from error


def _resolve_wav(data_dir: Path, audio_rel: str) -> Path:
    audio_path = Path(audio_rel)
    if audio_path.is_absolute() or ".." in audio_path.parts:
        raise DataError(f"Ścieżka audio musi być względna: {audio_rel}")
    candidates = (data_dir / audio_path, data_dir / audio_path.name)
    for candidate in candidates:
        try:
            candidate.resolve().relative_to(data_dir.resolve())
        except ValueError:
            continue
        if candidate.is_file():
            return candidate
    raise DataError(f"Nie znaleziono audio '{audio_rel}' w {data_dir}")


def load_clips(data_dir: Path, verify_sha: bool = True) -> list[Clip]:
    data_dir = Path(data_dir)
    gt_path = data_dir / "ground_truth.json"
    if not gt_path.is_file():
        raise DataError(f"Brak {gt_path}. Rozpakuj REHEAR.zip do {data_dir}")

    payload = _read_json(gt_path)
    if not isinstance(payload, list):
        raise DataError(f"{gt_path}: oczekiwano listy klipów")

    clips = []
    for item in payload:
        if not isinstance(item, dict):
            raise DataError(f"{gt_path}: wpis klipu musi być obiektem")
        try:
            wav_path = _resolve_wav(data_dir, item["audio"])
            expected_sha = item.get("sha256", "")
            if verify_sha and expected_sha:
                if sha256_file(wav_path) != expected_sha:
                    raise DataError(f"{wav_path.name}: sha256 nie zgadza się z ground_truth.json")

            segments = [
                RefSegment(
                    speaker=segment["speaker"],
                    start=float(segment["start_sec"]),
                    end=float(segment["end_sec"]),
                    text=segment["text"],
                )
                for segment in item["segments"]
            ]
            words = [
                RefWord(
                    speaker=word["speaker"],
                    start=float(word["start_sec"]),
                    end=float(word["end_sec"]),
                    text=word["text"],
                )
                for word in item["words"]
            ]
            noise_snr = item.get("artificial_noise_global_snr_db")
            clips.append(
                Clip(
                    id=str(item["id"]),
                    wav_path=wav_path,
                    duration=float(item["duration_sec"]),
                    meeting_id=str(item.get("meeting_id", "")),
                    source_start_sec=float(item.get("source_start_sec", 0)),
                    noise_snr_db=float(noise_snr) if noise_snr is not None else None,
                    sha256=str(expected_sha),
                    segments=segments,
                    words=words,
                )
            )
        except DataError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise DataError(f"Nieprawidłowy wpis klipu w {gt_path}: {error}") from error
    return clips


def load_questions(data_dir: Path) -> list[Question]:
    """Wczytuje questions_gt.json, a gdy go brak - questions.json."""
    data_dir = Path(data_dir)
    gt_path = data_dir / "questions_gt.json"
    plain_path = data_dir / "questions.json"
    path = gt_path if gt_path.is_file() else plain_path
    if not path.is_file():
        raise DataError(f"Brak pliku z pytaniami w {data_dir}")

    payload = _read_json(path)
    if not isinstance(payload, list):
        raise DataError(f"{path}: oczekiwano listy pytań")
    questions = []
    for item in payload:
        if not isinstance(item, dict):
            raise DataError(f"{path}: wpis pytania musi być obiektem")
        try:
            evidence: Optional[tuple[float, float]] = None
            if item.get("evidence_sec") is not None:
                values = item["evidence_sec"]
                if len(values) != 2:
                    raise ValueError("evidence_sec musi mieć dokładnie dwa czasy")
                evidence = (float(values[0]), float(values[1]))
            questions.append(
                Question(
                    audio_id=str(item["audio_id"]),
                    question=str(item["question"]),
                    answer=item.get("answer"),
                    evidence=evidence,
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            raise DataError(f"Nieprawidłowe pytanie w {path}: {error}") from error
    return questions


def read_rttm(path: Path) -> list[RefSegment]:
    """Czyta segmenty SPEAKER z RTTM; tekst nie występuje w tym formacie."""
    segments = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise DataError(f"Nie można odczytać {path}: {error}") from error

    for line_number, line in enumerate(lines, start=1):
        fields = line.split()
        if not fields or fields[0] != "SPEAKER":
            continue
        if len(fields) < 8:
            raise DataError(f"{path}:{line_number}: nieprawidłowy wiersz RTTM")
        try:
            start = float(fields[3])
            duration = float(fields[4])
        except ValueError as error:
            raise DataError(f"{path}:{line_number}: nieprawidłowy czas RTTM") from error
        segments.append(
            RefSegment(fields[7], start, round(start + duration, 4), "")
        )
    return segments

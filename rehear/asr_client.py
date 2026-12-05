"""Klient ASR z cache na dysku, retry oraz parsowaniem odpowiedzi."""
from __future__ import annotations

import json
import os
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import requests

from .audio_utils import clamp_segments, sha256_file, validate_for_asr
from .models import ASRResult, Segment

RETRYABLE_STATUS = {429, 502, 503, 504}


class ASRError(RuntimeError):
    """Błąd komunikacji lub nieprawidłowa odpowiedź ASR."""


@dataclass
class ASRResponse:
    result: ASRResult
    raw: dict
    cached: bool
    latency_sec: Optional[float]
    attempts: int


def _parse_segment_speakers(segment: dict) -> list[str]:
    speakers = segment.get("speakers", [])
    if not isinstance(speakers, list) or any(
        not isinstance(speaker, str) for speaker in speakers
    ):
        raise ValueError("'speakers' musi być listą etykiet tekstowych.")
    return speakers


def parse_asr_response(raw: dict, duration: float) -> ASRResult:
    """Konwertuje surowy JSON API do wyniku z kontrolą czasów segmentów."""
    if not isinstance(raw, dict) or not isinstance(raw.get("text"), str):
        raise ASRError(f"Nieoczekiwany format odpowiedzi ASR: {str(raw)[:200]}")

    raw_segments = raw.get("segments") or []
    if not isinstance(raw_segments, list):
        raise ASRError("Nieoczekiwany format odpowiedzi ASR: 'segments' musi być listą")
    try:
        segments = [
            Segment(
                float(segment["start"]),
                float(segment["end"]),
                str(segment.get("text", "")).strip(),
                _parse_segment_speakers(segment),
            )
            for segment in raw_segments
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise ASRError(f"Nieprawidłowy segment w odpowiedzi ASR: {error}") from error

    segments, warnings = clamp_segments(segments, duration)
    text = raw["text"].strip()
    reason = raw.get("reason")
    if not text:
        warnings.append(
            "ASR zwrócił pusty tekst" + (f" (reason={reason})" if reason else "")
        )
    if any(current.start < previous.start for previous, current in zip(segments, segments[1:])):
        warnings.append("segmenty ASR nie są posortowane czasowo")

    probability = raw.get("language_probability")
    try:
        probability = float(probability) if probability is not None else None
    except (TypeError, ValueError) as error:
        raise ASRError("Nieprawidłowe 'language_probability' w odpowiedzi ASR") from error

    language = raw.get("language")
    if language is not None and not isinstance(language, str):
        raise ASRError("Nieprawidłowe 'language' w odpowiedzi ASR")
    return ASRResult(
        text=text,
        language=language,
        language_probability=probability,
        segments=segments,
        reason=str(reason) if reason is not None else None,
        warnings=warnings,
    )


class ASRClient:
    def __init__(
        self,
        url: str,
        cache_dir: Path,
        timeout: float = 120.0,
        max_retries: int = 3,
        backoff_base: float = 2.0,
        session: Optional[requests.Session] = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if max_retries < 0:
            raise ValueError("max_retries nie może być ujemne")
        if timeout <= 0 or backoff_base < 0:
            raise ValueError("timeout musi być dodatni, a backoff_base nieujemny")
        self.url = url
        self.cache_dir = Path(cache_dir) / "asr"
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.session = session or requests.Session()
        self._sleep = sleep

    def _cache_path(self, sha: str, language: str, audio_mode: str) -> Path:
        return self.cache_dir / f"{sha[:16]}_{language}_{audio_mode}.json"

    def _write_cache(self, path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as cache_file:
                json.dump(payload, cache_file, ensure_ascii=False, indent=2)
            os.replace(temporary_path, path)
        except BaseException:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)
            raise

    def _post_with_retry(
        self, wav_path: Path, language: str, audio_mode: str
    ) -> tuple[dict, float, int]:
        last_error = "brak próby"
        for attempt in range(1, self.max_retries + 2):
            started_at = time.monotonic()
            try:
                with wav_path.open("rb") as audio_file:
                    response = self.session.post(
                        self.url,
                        files={"file": (wav_path.name, audio_file, "audio/wav")},
                        data={"audio_mode": audio_mode, "language": language},
                        timeout=self.timeout,
                    )
            except (requests.ConnectionError, requests.Timeout) as error:
                last_error = f"błąd sieci: {error}"
            else:
                latency = time.monotonic() - started_at
                if response.status_code == 200:
                    try:
                        payload = response.json()
                    except ValueError as error:
                        raise ASRError(f"HTTP 200, ale odpowiedź nie jest JSON-em: {error}") from error
                    if not isinstance(payload, dict):
                        raise ASRError("HTTP 200, ale odpowiedź ASR nie jest obiektem JSON")
                    return payload, latency, attempt

                last_error = f"HTTP {response.status_code}: {response.text[:300]}"
                if response.status_code not in RETRYABLE_STATUS:
                    raise ASRError(last_error)
                retry_after = response.headers.get("Retry-After", "")
                if attempt <= self.max_retries and retry_after.replace(".", "", 1).isdigit():
                    self._sleep(min(float(retry_after), 30.0))
                    continue

            if attempt <= self.max_retries:
                self._sleep(self.backoff_base**attempt + random.uniform(0, 1))

        raise ASRError(
            f"ASR niedostępny po {self.max_retries + 1} próbach. "
            f"Ostatni błąd: {last_error}"
        )

    def transcribe(
        self,
        wav_path: Path,
        language: str = "en",
        audio_mode: str = "raw",
        use_cache: bool = True,
    ) -> ASRResponse:
        wav_path = Path(wav_path)
        if language not in {"en", "pl", "auto"}:
            raise ValueError("language musi mieć wartość en, pl albo auto")
        if audio_mode not in {"raw", "enhanced"}:
            raise ValueError("audio_mode musi mieć wartość raw albo enhanced")

        info = validate_for_asr(wav_path)
        cache_path = self._cache_path(sha256_file(wav_path), language, audio_mode)

        if use_cache and cache_path.is_file():
            try:
                entry = json.loads(cache_path.read_text(encoding="utf-8"))
                raw = entry["response"]
                result = parse_asr_response(raw, info.duration_sec)
                latency = entry.get("latency_sec")
                return ASRResponse(result, raw, True, latency, 0)
            except (ValueError, KeyError, TypeError, ASRError):
                pass

        raw, latency, attempts = self._post_with_retry(wav_path, language, audio_mode)
        result = parse_asr_response(raw, info.duration_sec)
        self._write_cache(
            cache_path,
            {
                "request": {
                    "file": wav_path.name,
                    "language": language,
                    "audio_mode": audio_mode,
                },
                "latency_sec": round(latency, 3),
                "response": raw,
            },
        )
        return ASRResponse(result, raw, False, latency, attempts)

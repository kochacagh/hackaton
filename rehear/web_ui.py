"""Lokalny interfejs WWW do pytań o nagrania REHEAR."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import parse_qs, unquote, urlsplit

import requests

from .asr_client import ASRClient, ASRError, parse_asr_response
from .audio_utils import AudioError, MAX_FILE_BYTES, sha256_file, validate_for_asr
from .config import Config, load_config
from .data_loader import DataError, load_clips
from .models import Clip, WordSegment
from .qa import GroundedQAClient, QAError
from .diarization import (
    DiarizationError,
    DiarizationResult,
    LocalDiarizer,
    assign_speakers,
    assign_speakers_to_words,
)
from .word_asr import LocalWordTranscriber, WORD_ASR_MODEL

MAX_REQUEST_BYTES = 16 * 1024
MAX_UPLOAD_BYTES = MAX_FILE_BYTES
CLIP_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}\Z")
UI_HTML = Path(__file__).parent / "templates" / "index.html"


def _language_status(language: object) -> tuple[str, Optional[str]]:
    if not isinstance(language, str) or not language.strip():
        return (
            "language_unknown",
            "Nie udało się rozpoznać języka nagrania. Obsługiwany jest obecnie język angielski.",
        )
    normalized_language = language.strip().lower().split("-", maxsplit=1)[0]
    if normalized_language in {"en", "eng", "english"}:
        return "complete", None
    return (
        "unsupported_language",
        f"Wykryty język nagrania: {language}. Obsługiwany jest obecnie tylko język angielski.",
    )


class RehearHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        config: Config,
        clips: Optional[list[Clip]] = None,
        answerer_factory: Callable[..., GroundedQAClient] = GroundedQAClient,
        asr_client_factory: Callable[..., ASRClient] = ASRClient,
        diarizer_factory: Callable[..., LocalDiarizer] = LocalDiarizer,
        word_asr_factory: Callable[..., LocalWordTranscriber] = LocalWordTranscriber,
    ):
        self.config = config
        loaded_clips = clips if clips is not None else load_clips(config.data_dir)
        self.clips = {clip.id: clip for clip in loaded_clips}
        self.answerer_factory = answerer_factory
        self.asr_client = asr_client_factory(
            config.asr_url,
            config.cache_dir,
            timeout=config.asr_timeout,
            max_retries=config.asr_max_retries,
            backoff_base=config.asr_backoff_base,
        )
        self.diarizer = diarizer_factory(config.hf_token)
        self.word_transcriber = word_asr_factory(config.hf_token)
        self._state_lock = threading.Lock()
        self._scan_lock = threading.Lock()
        self._upload_lock = threading.Lock()
        self._transcription_states: dict[str, dict[str, str]] = {}
        self._diarization_states: dict[str, dict[str, object]] = {}
        self._word_asr_states: dict[str, dict[str, object]] = {}
        self._discovery_errors: dict[str, str] = {}
        self._known_audio_paths = {
            clip.wav_path.resolve() for clip in loaded_clips
        }
        self._transcription_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="rehear-asr"
        )
        self._diarization_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="rehear-diarization"
        )
        self._word_asr_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="rehear-word-asr"
        )
        self.index_html = UI_HTML.read_bytes()
        super().__init__(server_address, RehearRequestHandler)
        for clip in loaded_clips:
            self._queue_diarization(clip)

    def server_close(self) -> None:
        super().server_close()
        self._transcription_executor.shutdown(wait=True)
        self._diarization_executor.shutdown(wait=True)
        self._word_asr_executor.shutdown(wait=True)

    def refresh_audio_clips(self) -> None:
        audio_dir = self.config.data_dir / "audio"
        if not audio_dir.is_dir():
            return

        with self._scan_lock:
            for wav_path in sorted(audio_dir.iterdir()):
                if not wav_path.is_file() or wav_path.suffix.lower() != ".wav":
                    continue
                resolved_path = wav_path.resolve()
                if resolved_path in self._known_audio_paths:
                    continue
                clip_id = wav_path.stem
                if not CLIP_ID_PATTERN.fullmatch(clip_id):
                    self._set_discovery_error(
                        wav_path.name,
                        "Nazwa pliku może zawierać tylko litery, cyfry, kropki, "
                        "myślniki i podkreślenia; musi zaczynać się od litery lub cyfry.",
                    )
                    continue
                if clip_id in self.clips:
                    self._set_discovery_error(
                        wav_path.name,
                        f"Identyfikator '{clip_id}' jest już używany przez inne nagranie.",
                    )
                    continue

                try:
                    info = validate_for_asr(wav_path)
                    audio_sha256 = sha256_file(wav_path)
                except (AudioError, OSError) as error:
                    self._set_discovery_error(wav_path.name, str(error))
                    continue

                clip = Clip(
                    id=clip_id,
                    wav_path=wav_path,
                    duration=info.duration_sec,
                    meeting_id="",
                    source_start_sec=0.0,
                    noise_snr_db=None,
                    sha256=audio_sha256,
                    segments=[],
                    words=[],
                )
                self._known_audio_paths.add(resolved_path)
                with self._state_lock:
                    self._discovery_errors.pop(wav_path.name, None)
                transcript_state = self._current_transcription_state(clip)
                with self._state_lock:
                    self.clips[clip.id] = clip
                    if transcript_state is not None:
                        self._transcription_states[clip.id] = transcript_state
                    else:
                        self._transcription_states.pop(clip.id, None)
                if transcript_state is None:
                    self._queue_diarization(clip)
                    self._queue_transcription(clip)
                else:
                    self._queue_diarization(clip)

    def save_uploaded_audio(self, filename: str, content: bytes) -> str:
        if (
            not filename
            or len(filename) > 255
            or any(separator in filename for separator in ("/", "\\", ":"))
            or any(ord(character) < 32 for character in filename)
        ):
            raise ValueError("Nieprawidłowa nazwa pliku.")
        if Path(filename).suffix.lower() != ".wav":
            raise ValueError("Wgraj plik WAV.")

        clip_id_base = re.sub(
            r"[^A-Za-z0-9._-]+", "_", Path(filename).stem
        ).strip("._-")
        if not clip_id_base:
            raise ValueError("Nazwa pliku musi zawierać litery lub cyfry.")

        audio_dir = self.config.data_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        content_sha256 = hashlib.sha256(content).hexdigest()
        with self._upload_lock:
            temporary_path: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=audio_dir,
                    prefix=".rehear-upload-",
                    suffix=".tmp",
                    delete=False,
                ) as temporary_file:
                    temporary_file.write(content)
                    temporary_path = Path(temporary_file.name)
                if temporary_path is None:
                    raise OSError("Nie udało się utworzyć pliku tymczasowego.")
                try:
                    validate_for_asr(temporary_path)
                except AudioError as error:
                    raise AudioError(f"{filename}: {error}") from error

                clip_ids = [
                    clip_id_base[:100],
                    f"{clip_id_base[:90]}_{content_sha256[:8]}",
                    f"{clip_id_base[:34]}_{content_sha256}",
                ]
                for clip_id in clip_ids:
                    with self._state_lock:
                        existing_clip = self.clips.get(clip_id)
                    if existing_clip is not None:
                        if sha256_file(existing_clip.wav_path) == content_sha256:
                            self._retry_transcription_if_failed(existing_clip)
                            return clip_id
                        continue

                    destination = audio_dir / f"{clip_id}.wav"
                    if destination.is_file():
                        if sha256_file(destination) == content_sha256:
                            self.refresh_audio_clips()
                            return clip_id
                        continue

                    os.replace(temporary_path, destination)
                    temporary_path = None
                    self.refresh_audio_clips()
                    return clip_id

                raise OSError("Nie udało się utworzyć unikalnej nazwy dla nagrania.")
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

    def _retry_transcription_if_failed(self, clip: Clip) -> None:
        with self._state_lock:
            state = self._transcription_states.get(clip.id, {})
        transcript_path = self.config.out_dir / "asr" / f"{clip.id}.json"
        if state.get("status") == "error" or (
            not state and not transcript_path.is_file()
        ):
            self._queue_transcription(clip)

    def _queue_transcription(self, clip: Clip) -> None:
        with self._state_lock:
            state = self._transcription_states.get(clip.id, {})
            if state.get("status") in {"queued", "processing"}:
                return
            self._transcription_states[clip.id] = {"status": "queued"}
        future = self._transcription_executor.submit(
            self._transcribe_discovered_clip, clip
        )
        future.add_done_callback(
            lambda completed, item_id=clip.id: self._record_unexpected_failure(
                item_id, completed
            )
        )

    def _set_discovery_error(self, file_name: str, message: str) -> None:
        with self._state_lock:
            self._discovery_errors[file_name] = message

    def _current_transcription_state(
        self, clip: Clip
    ) -> Optional[dict[str, str]]:
        path = self.config.out_dir / "asr" / f"{clip.id}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (
            not isinstance(payload, dict)
            or payload.get("audio_sha256") != clip.sha256
            or payload.get("language_mode") != "auto"
            or not isinstance(payload.get("asr"), dict)
        ):
            return None
        status, message = _language_status(payload["asr"].get("language"))
        return {"status": status, **({"error": message} if message else {})}

    def _record_unexpected_failure(
        self,
        clip_id: str,
        future: concurrent.futures.Future[None],
    ) -> None:
        error = future.exception()
        if error is not None:
            with self._state_lock:
                self._transcription_states[clip_id] = {
                    "status": "error",
                    "error": f"Nieoczekiwany błąd transkrypcji: {error}",
                }

    def _transcribe_discovered_clip(self, clip: Clip) -> None:
        with self._state_lock:
            self._transcription_states[clip.id] = {"status": "processing"}
        try:
            response = self.asr_client.transcribe(clip.wav_path, language="auto")
            output_path = self.config.out_dir / "asr" / f"{clip.id}.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(
                    {
                        "clip": clip.id,
                        "audio_sha256": clip.sha256,
                        "language_mode": "auto",
                        "asr": response.result.to_dict(),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except (
            ASRError,
            AudioError,
            OSError,
            ValueError,
            requests.RequestException,
        ) as error:
            with self._state_lock:
                self._transcription_states[clip.id] = {
                    "status": "error",
                    "error": str(error),
                }
            return

        status, message = _language_status(response.result.language)
        with self._state_lock:
                self._transcription_states[clip.id] = (
                    {"status": status, **({"error": message} if message else {})}
                )
        self._queue_diarization(clip)

    def _current_diarization_result(
        self, clip: Clip
    ) -> Optional[DiarizationResult]:
        path = self.config.out_dir / "diarization" / f"{clip.id}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (
                not isinstance(payload, dict)
                or payload.get("audio_sha256") != clip.sha256
            ):
                return None
            return DiarizationResult.from_dict(payload.get("diarization"))
        except (OSError, ValueError, TypeError):
            return None

    @staticmethod
    def _diarization_signature(result: DiarizationResult) -> str:
        turns = [
            {"speaker": turn.speaker, "start": turn.start, "end": turn.end}
            for turn in result.turns
        ]
        encoded = json.dumps(turns, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _current_word_result(
        self, clip: Clip, diarization: DiarizationResult
    ) -> Optional[list[dict[str, object]]]:
        path = self.config.out_dir / "word_asr" / f"{clip.id}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (
                not isinstance(payload, dict)
                or payload.get("audio_sha256") != clip.sha256
                or payload.get("model") != WORD_ASR_MODEL
                or payload.get("diarization_signature")
                != self._diarization_signature(diarization)
                or not isinstance(payload.get("words"), list)
            ):
                return None
            words = []
            for item in payload["words"]:
                if not isinstance(item, dict):
                    return None
                start = float(item["start"])
                end = float(item["end"])
                text = item["text"]
                speakers = item.get("speakers", [])
                if (
                    not math.isfinite(start)
                    or not math.isfinite(end)
                    or start < 0
                    or end <= start
                    or end > clip.duration
                    or not isinstance(text, str)
                    or not text.strip()
                    or not isinstance(speakers, list)
                    or any(
                        not isinstance(speaker, str)
                        or speaker not in diarization.speakers
                        for speaker in speakers
                    )
                ):
                    return None
                words.append(
                    {
                        "start": start,
                        "end": end,
                        "text": text,
                        "speakers": speakers,
                    }
                )
            return words
        except (OSError, KeyError, TypeError, ValueError):
            return None

    def _queue_diarization(self, clip: Clip) -> None:
        result = self._current_diarization_result(clip)
        if result is not None:
            with self._state_lock:
                self._diarization_states[clip.id] = {
                    "status": "complete",
                    **result.to_dict(),
                }
            self._queue_word_asr(clip, result)
            return
        if not self.config.hf_token.strip():
            with self._state_lock:
                self._diarization_states[clip.id] = {
                    "status": "not_configured",
                    "error": (
                        "Dodaj REHEAR_HF_TOKEN w pliku .env, aby uruchomić "
                        "lokalną diarizację."
                    ),
                }
            return
        asr_path = self.config.out_dir / "asr" / f"{clip.id}.json"
        try:
            saved_asr = json.loads(asr_path.read_text(encoding="utf-8"))
            has_current_asr = (
                isinstance(saved_asr, dict)
                and isinstance(saved_asr.get("asr"), dict)
                and (
                    saved_asr.get("audio_sha256") is None
                    or saved_asr.get("audio_sha256") == clip.sha256
                )
            )
        except (OSError, ValueError):
            has_current_asr = False
        if not has_current_asr:
            with self._state_lock:
                self._diarization_states[clip.id] = {"status": "waiting_asr"}
            return
        with self._state_lock:
            state = self._diarization_states.get(clip.id, {})
            if state.get("status") in {"queued", "processing"}:
                return
            self._diarization_states[clip.id] = {"status": "queued"}
        future = self._diarization_executor.submit(
            self._diarize_clip, clip
        )
        future.add_done_callback(
            lambda completed, item_id=clip.id: self._record_diarization_failure(
                item_id, completed
            )
        )

    def _queue_word_asr(
        self, clip: Clip, diarization: DiarizationResult
    ) -> None:
        words = self._current_word_result(clip, diarization)
        if words is not None:
            with self._state_lock:
                self._word_asr_states[clip.id] = {
                    "status": "complete",
                    "words": words,
                }
            return
        with self._state_lock:
            state = self._word_asr_states.get(clip.id, {})
            if state.get("status") in {"queued", "processing"}:
                return
            self._word_asr_states[clip.id] = {"status": "queued"}
        future = self._word_asr_executor.submit(
            self._transcribe_words, clip, diarization
        )
        future.add_done_callback(
            lambda completed, item_id=clip.id: self._record_word_asr_failure(
                item_id, completed
            )
        )

    def _record_word_asr_failure(
        self,
        clip_id: str,
        future: concurrent.futures.Future[None],
    ) -> None:
        error = future.exception()
        if error is not None:
            with self._state_lock:
                self._word_asr_states[clip_id] = {
                    "status": "error",
                    "error": (
                        "Lokalny ASR słów nie powiódł się: "
                        f"{self._redact_hf_token(error)}"
                    ),
                }

    def _transcribe_words(
        self, clip: Clip, diarization: DiarizationResult
    ) -> None:
        with self._state_lock:
            self._word_asr_states[clip.id] = {"status": "processing"}
        words = self.word_transcriber.transcribe(clip.wav_path, clip.duration)
        words = assign_speakers_to_words(words, diarization)
        serialized_words = [
            {
                "start": word.start,
                "end": word.end,
                "text": word.text,
                "speakers": word.speakers,
            }
            for word in words
        ]
        output_path = self.config.out_dir / "word_asr" / f"{clip.id}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                {
                    "clip": clip.id,
                    "audio_sha256": clip.sha256,
                    "model": WORD_ASR_MODEL,
                    "diarization_signature": self._diarization_signature(
                        diarization
                    ),
                    "words": serialized_words,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        with self._state_lock:
            self._word_asr_states[clip.id] = {
                "status": "complete",
                "words": serialized_words,
            }

    def _record_diarization_failure(
        self,
        clip_id: str,
        future: concurrent.futures.Future[None],
    ) -> None:
        error = future.exception()
        if error is not None:
            with self._state_lock:
                self._diarization_states[clip_id] = {
                    "status": "error",
                    "error": (
                        "Nieoczekiwany błąd diarizacji: "
                        f"{self._redact_hf_token(error)}"
                    ),
                }

    def _redact_hf_token(self, error: BaseException) -> str:
        message = str(error)
        if self.config.hf_token:
            message = message.replace(self.config.hf_token, "[redacted]")
        return message

    def _diarize_clip(self, clip: Clip) -> None:
        with self._state_lock:
            self._diarization_states[clip.id] = {"status": "processing"}
        try:
            result = self.diarizer.diarize(clip.wav_path, clip.duration)
            transcript_path = self.config.out_dir / "asr" / f"{clip.id}.json"
            saved_asr = json.loads(transcript_path.read_text(encoding="utf-8"))
            transcript = parse_asr_response(saved_asr["asr"], clip.duration)
            assign_speakers(transcript, result)

            diarization_path = (
                self.config.out_dir / "diarization" / f"{clip.id}.json"
            )
            diarization_path.parent.mkdir(parents=True, exist_ok=True)
            diarization_path.write_text(
                json.dumps(
                    {
                        "clip": clip.id,
                        "audio_sha256": clip.sha256,
                        "diarization": result.to_dict(),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            saved_asr["asr"] = transcript.to_dict()
            transcript_path.write_text(
                json.dumps(saved_asr, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except (
            ASRError,
            DiarizationError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
        ) as error:
            with self._state_lock:
                self._diarization_states[clip.id] = {
                    "status": "error",
                    "error": self._redact_hf_token(error),
                }
            return
        with self._state_lock:
            self._diarization_states[clip.id] = {
                "status": "complete",
                **result.to_dict(),
            }
        self._queue_word_asr(clip, result)


class RehearRequestHandler(BaseHTTPRequestHandler):
    server: RehearHTTPServer

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict | list) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            self._send_bytes(200, "text/html; charset=utf-8", self.server.index_html)
            return
        if path == "/api/clips":
            self.server.refresh_audio_clips()
            with self.server._state_lock:
                clips = []
                for clip in self.server.clips.values():
                    state = self.server._transcription_states.get(clip.id, {})
                    diarization = self.server._diarization_states.get(
                        clip.id, {"status": "not_configured"}
                    )
                    word_asr = self.server._word_asr_states.get(
                        clip.id,
                        {"status": "waiting_diarization", "words": []},
                    )
                    asr_available = (
                        state.get("status") == "complete"
                        if state
                        else (
                            self.server.config.out_dir
                            / "asr"
                            / f"{clip.id}.json"
                        ).is_file()
                    )
                    clips.append(
                        {
                            "id": clip.id,
                            "duration_sec": clip.duration,
                            "audio_url": f"/audio/{clip.id}",
                            "asr_available": asr_available,
                            "transcription_status": state.get(
                                "status", "complete" if asr_available else "missing"
                            ),
                            "transcription_error": state.get("error"),
                            "diarization_status": diarization.get(
                                "status", "not_configured"
                            ),
                            "diarization_error": diarization.get("error"),
                            "speakers": diarization.get("speakers", []),
                            "speaker_turns": diarization.get("turns", []),
                            "word_asr_status": word_asr.get(
                                "status", "waiting_diarization"
                            ),
                            "word_asr_error": word_asr.get("error"),
                            "speaker_words": word_asr.get("words", []),
                        }
                    )
                errors = [
                    {"file": file_name, "message": message}
                    for file_name, message in sorted(
                        self.server._discovery_errors.items()
                    )
                ]
            self._send_json(200, {"clips": clips, "errors": errors})
            return
        if path.startswith("/audio/"):
            clip_id = unquote(path[len("/audio/") :])
            clip = self.server.clips.get(clip_id)
            if clip is None:
                self._send_json(404, {"error": "Nie znaleziono klipu."})
                return
            try:
                audio = clip.wav_path.read_bytes()
            except OSError:
                self._send_json(404, {"error": "Nie można odczytać pliku audio."})
                return
            self._send_bytes(200, "audio/wav", audio)
            return
        self._send_json(404, {"error": "Nie znaleziono zasobu."})

    def do_POST(self) -> None:
        parsed_path = urlsplit(self.path)
        if parsed_path.path == "/api/upload":
            self._handle_upload(parsed_path.query)
            return
        if parsed_path.path != "/api/ask":
            self._send_json(404, {"error": "Nie znaleziono zasobu."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(400, {"error": "Nieprawidłowy nagłówek Content-Length."})
            return
        if content_length <= 0:
            self._send_json(400, {"error": "Puste żądanie."})
            return
        if content_length > MAX_REQUEST_BYTES:
            self._send_json(413, {"error": "Żądanie jest za duże."})
            return
        try:
            request = json.loads(self.rfile.read(content_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Treść żądania musi być poprawnym JSON-em UTF-8."})
            return
        if (
            not isinstance(request, dict)
            or not isinstance(request.get("clip_id"), str)
            or not isinstance(request.get("question"), str)
            or not request["question"].strip()
        ):
            self._send_json(400, {"error": "Podaj clip_id i niepuste question."})
            return

        clip = self.server.clips.get(request["clip_id"])
        if clip is None:
            self._send_json(404, {"error": "Nie znaleziono klipu."})
            return
        with self.server._state_lock:
            transcription_state = self.server._transcription_states.get(clip.id)
        if transcription_state and transcription_state["status"] != "complete":
            message = transcription_state.get(
                "error", "Poczekaj na zakończenie transkrypcji."
            )
            self._send_json(409, {"error": message})
            return
        asr_path = self.server.config.out_dir / "asr" / f"{clip.id}.json"
        try:
            saved_asr = json.loads(asr_path.read_text(encoding="utf-8"))
            transcript = parse_asr_response(saved_asr["asr"], clip.duration)
            diarization = self.server._current_diarization_result(clip)
            if diarization is not None:
                assign_speakers(transcript, diarization)
        except FileNotFoundError:
            self._send_json(
                409,
                {
                    "error": (
                        f"Brak transkrypcji. Najpierw uruchom ASR dla {clip.id}."
                    )
                },
            )
            return
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ASRError) as error:
            self._send_json(422, {"error": f"Nie można wczytać transkrypcji: {error}"})
            return

        try:
            answerer = self.server.answerer_factory(
                self.server.config.llm_base_url,
                self.server.config.llm_model,
                api_key=self.server.config.llm_api_key,
                timeout=self.server.config.llm_timeout,
            )
            result = answerer.answer(request["question"], transcript)
        except (ValueError, QAError) as error:
            self._send_json(502, {"error": f"Nie udało się uzyskać odpowiedzi: {error}"})
            return

        question = request["question"].strip()
        result_payload = {
            "clip": clip.id,
            **result.to_dict(),
            "asr_warnings": transcript.warnings,
        }
        query_hash = hashlib.sha256(question.encode("utf-8")).hexdigest()[:8]
        output_path = self.server.config.out_dir / "qa" / f"{clip.id}_{query_hash}.json"
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(result_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as error:
            self._send_json(500, {"error": f"Nie można zapisać odpowiedzi: {error}"})
            return

        result_payload["saved_as"] = str(output_path.relative_to(self.server.config.out_dir))
        self._send_json(200, result_payload)

    def _handle_upload(self, query: str) -> None:
        filenames = parse_qs(query, keep_blank_values=True).get("filename", [])
        if len(filenames) != 1:
            self._send_json(400, {"error": "Wybierz jeden plik WAV do wgrania."})
            return
        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(400, {"error": "Nieprawidłowy nagłówek Content-Length."})
            return
        if content_length <= 0:
            self._send_json(400, {"error": "Wybrany plik jest pusty."})
            return
        if content_length > MAX_UPLOAD_BYTES:
            self._send_json(413, {"error": "Maksymalny rozmiar pliku to 16 MiB."})
            return

        content = self.rfile.read(content_length)
        if len(content) != content_length:
            self._send_json(400, {"error": "Nie udało się odczytać całego pliku."})
            return
        try:
            clip_id = self.server.save_uploaded_audio(filenames[0], content)
        except (AudioError, ValueError) as error:
            self._send_json(400, {"error": str(error)})
            return
        except OSError as error:
            self._send_json(500, {"error": f"Nie można zapisać nagrania: {error}"})
            return

        with self.server._state_lock:
            state = self.server._transcription_states.get(clip_id, {})
        self._send_json(
            201,
            {
                "id": clip_id,
                "transcription_status": state.get("status", "complete"),
            },
        )


def main(argv: list[str] | None = None) -> int:
    config = load_config()
    parser = argparse.ArgumentParser(description="Uruchamia lokalny interfejs RE:HEAR.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Nie otwieraj przeglądarki.")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port musi być z zakresu 1–65535.")

    try:
        clips = load_clips(config.data_dir)
    except DataError as error:
        print(f"BŁĄD DANYCH: {error}", file=sys.stderr)
        return 2

    try:
        server = RehearHTTPServer(("127.0.0.1", args.port), config, clips)
    except OSError as error:
        print(f"Nie można uruchomić serwera: {error}", file=sys.stderr)
        return 1

    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"RE:HEAR działa pod adresem {url}")
    print("Zatrzymaj serwer skrótem Ctrl+C.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nZatrzymuję interfejs.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI: ASR dla klipów REHEAR i bazowy WER."""
from __future__ import annotations

import argparse
import json
import sys

from .asr_client import ASRClient, ASRError
from .config import load_config
from .data_loader import DataError, load_clips
from .metrics import overlap_seconds, reference_text, wer


def main(argv: list[str] | None = None) -> int:
    config = load_config()
    parser = argparse.ArgumentParser(
        description="Transkrypcja klipów RE:HEAR + bazowy WER"
    )
    parser.add_argument("--data-dir", default=str(config.data_dir))
    parser.add_argument("--clips", nargs="*", help="ID klipów (domyślnie wszystkie)")
    parser.add_argument("--language", choices=["en", "pl", "auto"], default="en")
    parser.add_argument("--audio-mode", choices=["raw", "enhanced"], default="raw")
    parser.add_argument("--no-cache", action="store_true", help="Wymuś zapytanie do API")
    args = parser.parse_args(argv)

    try:
        clips = load_clips(args.data_dir)
    except DataError as error:
        print(f"BŁĄD DANYCH: {error}", file=sys.stderr)
        return 2
    if args.clips:
        requested = set(args.clips)
        clips = [clip for clip in clips if clip.id in requested]
        if not clips:
            print("Żaden z podanych klipów nie istnieje.", file=sys.stderr)
            return 2

    client = ASRClient(
        config.asr_url,
        config.cache_dir,
        timeout=config.asr_timeout,
        max_retries=config.asr_max_retries,
        backoff_base=config.asr_backoff_base,
    )
    out_asr = config.out_dir / "asr"
    out_asr.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = 0

    print(
        f"{'klip':<11}{'SNR':>5}{'mówców':>7}{'overlap':>9}"
        f"{'WER':>8}{'czas[s]':>9}  cache  uwagi"
    )
    for clip in clips:
        try:
            response = client.transcribe(
                clip.wav_path,
                args.language,
                args.audio_mode,
                use_cache=not args.no_cache,
            )
        except ASRError as error:
            failures += 1
            print(f"{clip.id:<11} BŁĄD: {error}")
            rows.append({"id": clip.id, "error": str(error)})
            continue

        score = wer(reference_text(clip), response.result.text)
        row = {
            "id": clip.id,
            "noise_snr_db": clip.noise_snr_db,
            "n_speakers": len(clip.speakers),
            "overlap_sec_ref": round(overlap_seconds(clip.segments), 2),
            "wer": score,
            "asr_latency_sec": response.latency_sec,
            "cached": response.cached,
            "attempts": response.attempts,
            "warnings": response.result.warnings,
            "language": response.result.language,
        }
        rows.append(row)
        (out_asr / f"{clip.id}.json").write_text(
            json.dumps(
                {"clip": clip.id, "asr": response.result.to_dict()},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        snr = "-" if clip.noise_snr_db is None else f"{clip.noise_snr_db:g}"
        wer_text = "n/a" if score is None else f"{score:.2f}"
        latency = "-" if response.latency_sec is None else f"{response.latency_sec:.1f}"
        print(
            f"{clip.id:<11}{snr:>5}{len(clip.speakers):>7}"
            f"{row['overlap_sec_ref']:>9.1f}{wer_text:>8}{latency:>9}  "
            f"{'tak' if response.cached else 'nie':<6} "
            f"{len(response.result.warnings) or ''}"
        )

    scored = [row["wer"] for row in rows if row.get("wer") is not None]
    summary = {
        "language": args.language,
        "audio_mode": args.audio_mode,
        "mean_wer": sum(scored) / len(scored) if scored else None,
        "clips": rows,
    }
    config.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = config.out_dir / "baseline_asr.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if scored:
        print(f"\nŚrednie WER: {summary['mean_wer']:.3f}  (zapisano {summary_path})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

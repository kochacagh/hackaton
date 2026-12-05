"""CLI do zadawania pytań z odpowiedziami opartymi na transkrypcji i cytatach."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

from .asr_client import ASRError, parse_asr_response
from .config import load_config
from .data_loader import DataError, load_clips
from .qa import GroundedQAClient, QAError


def main(argv: list[str] | None = None) -> int:
    config = load_config()
    parser = argparse.ArgumentParser(
        description="Odpowiedz na pytanie o klip RE:HEAR z cytatami czasowymi."
    )
    parser.add_argument("--clip", required=True, help="ID klipu, np. hear_p_001")
    parser.add_argument("--question", required=True, help="Pytanie o treść nagrania")
    parser.add_argument("--data-dir", default=str(config.data_dir))
    parser.add_argument("--asr-file", help="Domyślnie outputs/asr/<clip>.json")
    parser.add_argument("--output", help="Opcjonalna ścieżka pliku wynikowego JSON")
    args = parser.parse_args(argv)

    try:
        clips = load_clips(args.data_dir)
    except DataError as error:
        print(f"BŁĄD DANYCH: {error}", file=sys.stderr)
        return 2
    clip = next((item for item in clips if item.id == args.clip), None)
    if clip is None:
        print(f"Nie znaleziono klipu: {args.clip}", file=sys.stderr)
        return 2

    asr_path = (
        args.asr_file
        if args.asr_file
        else config.out_dir / "asr" / f"{clip.id}.json"
    )
    try:
        saved = json.loads(asr_path.read_text(encoding="utf-8"))
        asr_payload = saved["asr"]
        transcript = parse_asr_response(asr_payload, clip.duration)
    except FileNotFoundError:
        print(
            f"Brak transkrypcji {asr_path}. Najpierw uruchom: "
            f"python -m rehear.run_asr --clips {clip.id}",
            file=sys.stderr,
        )
        return 2
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ASRError) as error:
        print(f"Nie można wczytać transkrypcji {asr_path}: {error}", file=sys.stderr)
        return 2

    if not config.llm_base_url:
        print(
            "Brak REHEAR_LLM_BASE_URL. Skopiuj .env.example do .env "
            "albo ustaw zmienną środowiskową.",
            file=sys.stderr,
        )
        return 2
    try:
        result = GroundedQAClient(
            config.llm_base_url,
            config.llm_model,
            api_key=config.llm_api_key,
            timeout=config.llm_timeout,
        ).answer(args.question, transcript)
    except (ValueError, QAError) as error:
        print(f"BŁĄD LLM: {error}", file=sys.stderr)
        return 1

    result_payload = {
        "clip": clip.id,
        **result.to_dict(),
        "asr_warnings": transcript.warnings,
    }
    query_hash = hashlib.sha256(args.question.encode("utf-8")).hexdigest()[:8]
    output_path = (
        args.output
        if args.output
        else config.out_dir / "qa" / f"{clip.id}_{query_hash}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nOdpowiedź: {result.answer}")
    print(f"Pewność modelu: {result.confidence}")
    if result.evidence:
        print("Fragmenty źródłowe (czas w nagraniu):")
        for item in result.evidence:
            print(
                f"[{item.segment_id} {item.start:.2f}-{item.end:.2f} s] "
                f"{item.text}"
            )
    else:
        print("Nie znaleziono wystarczającego fragmentu źródłowego.")
    print(f"Wynik zapisano w: {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

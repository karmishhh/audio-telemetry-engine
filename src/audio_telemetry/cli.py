"""``ate-probe``: run the full pipeline on a file and print the JSON telemetry report.

ate-probe call.ulaw
ate-probe meeting.wav --enhancer deepfilternet3 --diarize --speakers 3
ate-probe input.webm --enhancer rnnoise --export ulaw_8k -o out.ulaw
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from audio_telemetry.core.orchestrator import process
from audio_telemetry.processors.codec import export
from audio_telemetry.schemas import EXPORT_PRESETS, PipelineConfig, RawHints


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ate-probe", description=__doc__.splitlines()[0])
    ap.add_argument("path", type=Path)
    ap.add_argument("--codec", choices=["pcm_s16le", "pcm_s16be", "pcm_mulaw", "pcm_alaw"])
    ap.add_argument("--rate", type=int, help="sample-rate hint for headerless input")
    ap.add_argument(
        "--enhancer", default="gtcrn", choices=["none", "gtcrn", "rnnoise", "deepfilternet3"]
    )
    ap.add_argument("--no-vad", action="store_true")
    ap.add_argument("--diarize", action="store_true")
    ap.add_argument("--diarizer", default="auto",
                    choices=["auto", "sherpa-onnx", "nemo-sortformer", "single"])  # fmt: skip
    ap.add_argument("--speakers", type=int, help="known number of speakers")
    ap.add_argument("--no-dnsmos", action="store_true")
    ap.add_argument("--full", action="store_true", help="include per-frame VAD probabilities")
    ap.add_argument("--export", choices=sorted(EXPORT_PRESETS))
    ap.add_argument("-o", "--output", type=Path)
    args = ap.parse_args(argv)

    hints = RawHints(codec=args.codec, sample_rate=args.rate) if (args.codec or args.rate) else None
    cfg = PipelineConfig(
        enhancer=args.enhancer,
        vad=not args.no_vad,
        diarization=args.diarize,
        diarizer=args.diarizer,
        num_speakers=args.speakers,
        dnsmos=not args.no_dnsmos,
    )
    result = process(args.path.read_bytes(), cfg, filename=args.path.name, hints=hints)
    report = result.report.model_dump(mode="json")
    if not args.full and report.get("vad"):
        report["vad"]["probabilities"] = f"<{len(report['vad']['probabilities'])} frames>"
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.export:
        out_audio = export(result.output_signal, EXPORT_PRESETS[args.export])
        out = args.output or args.path.with_suffix(f".enhanced.{out_audio.extension}")
        out.write_bytes(out_audio.data)
        print(f"wrote {out} ({len(out_audio.data)} bytes, {out_audio.mime_type})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

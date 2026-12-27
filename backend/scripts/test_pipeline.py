"""CLI tool to audit the offline Karaoke Studio DSP pipeline independently of the UI."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal, cast

from backend.schemas import ScaleMode
from backend.services import (
    KARAOKE_SAMPLE_RATE,
    analyze_backing_track,
    convert_to_beat_wav_48k24,
    normalize_key_name,
    run_karaoke_enhancement_pipeline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run and audit the transparent karaoke vocal enhancement pipeline.",
    )
    parser.add_argument("--beat", type=Path, required=True, help="Path to backing track audio file")
    parser.add_argument("--vocal", type=Path, required=True, help="Path to raw vocal recording")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/cli_audit"),
        help="Output directory for final_mix.mp3, raw_mix.mp3, and audit_report.json",
    )
    parser.add_argument("--latency-ms", type=float, default=0.0, help="Vocal offset in ms (-250..+250)")
    parser.add_argument("--key", type=str, default=None, help="Optional key override (e.g. C, Eb, F#)")
    parser.add_argument(
        "--scale",
        type=str,
        choices=["major", "minor"],
        default=None,
        help="Optional scale override",
    )
    parser.add_argument("--strength", type=float, default=0.70, help="Correction strength (0.0..1.0)")
    parser.add_argument("--reverb", type=float, default=0.25, help="Reverb send amount (0.0..1.0)")
    parser.add_argument("--vocal-gain-db", type=float, default=0.0, help="User vocal trim (-6..+6 dB)")
    parser.add_argument(
        "--shifter",
        type=str,
        choices=["rubberband", "parselmouth", "auto"],
        default="rubberband",
        help="Formant-preserving pitch shifter backend",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    beat_48k = out_dir / "beat_48k24.wav"
    convert_to_beat_wav_48k24(args.beat.resolve(), beat_48k, sample_rate=KARAOKE_SAMPLE_RATE)
    analysis = analyze_backing_track(beat_48k)

    key_used = normalize_key_name(args.key) if args.key else analysis.detected_key
    scale_used: ScaleMode = (
        cast(ScaleMode, args.scale) if args.scale else analysis.detected_scale
    )

    def log_progress(stage: str, progress: float, message: str) -> None:
        print(f"[{int(progress * 100):3d}%] {stage}: {message}")

    result = run_karaoke_enhancement_pipeline(
        beat_path=beat_48k,
        vocal_path=args.vocal.resolve(),
        output_dir=out_dir,
        key=key_used,
        scale=scale_used,
        tuning_offset_cents=analysis.tuning_offset_cents,
        latency_offset_ms=args.latency_ms,
        correction_strength=args.strength,
        reverb_amount=args.reverb,
        vocal_gain_db=args.vocal_gain_db,
        shifter_backend=cast(Literal["rubberband", "parselmouth", "auto"], args.shifter),
        progress_cb=log_progress,
    )

    report = {
        "analysis": asdict(analysis),
        "key_used": result.key_used,
        "scale_used": result.scale_used,
        "tuning_offset_cents": result.tuning_offset_cents,
        "latency_offset_ms": result.latency_offset_ms,
        "correction_strength": result.correction_strength,
        "reverb_amount": result.reverb_amount,
        "vocal_gain_db": result.vocal_gain_db,
        "auto_vocal_gain_db": result.auto_vocal_gain_db,
        "integrated_lufs": result.integrated_lufs,
        "true_peak_dbfs": result.true_peak_dbfs,
        "denoise_backend": result.denoise_backend,
        "fx_backend": result.fx_backend,
        "f0_backend": result.pitch.f0_backend,
        "shifter_backend": result.pitch.shifter_backend,
        "notes_detected": result.pitch.notes_detected,
        "notes_corrected": result.pitch.notes_corrected,
        "notes_deadband_skipped": result.pitch.notes_deadband_skipped,
        "mean_abs_shift_cents": result.pitch.mean_abs_shift_cents,
        "max_abs_shift_cents": result.pitch.max_abs_shift_cents,
        "final_mix_path": str(result.final_mix_path),
        "raw_mix_path": str(result.raw_mix_path),
        "notes": [asdict(n) for n in result.pitch.notes],
    }
    report_path = out_dir / "audit_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n--- Karaoke DSP Audit Summary ---")
    print(f"Key/Scale      : {result.key_used} {result.scale_used} (tuning {result.tuning_offset_cents:+.1f} cents)")
    print(f"BPM / Duration : {analysis.bpm:.1f} BPM / {result.duration_sec:.2f} s")
    print(f"Backends       : f0={result.pitch.f0_backend}, shifter={result.pitch.shifter_backend}, "
          f"denoise={result.denoise_backend}, fx={result.fx_backend}")
    print(f"Notes          : {result.pitch.notes_detected} detected, {result.pitch.notes_corrected} corrected, "
          f"{result.pitch.notes_deadband_skipped} deadband-skipped")
    print(f"Shift (cents)  : mean={result.pitch.mean_abs_shift_cents:.1f}, max={result.pitch.max_abs_shift_cents:.1f}")
    print(f"Mastering      : {result.integrated_lufs:.2f} LUFS, peak {result.true_peak_dbfs:.2f} dBFS")
    print(f"Outputs        : {result.final_mix_path}\n"
          f"                 {result.raw_mix_path}\n"
          f"                 {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

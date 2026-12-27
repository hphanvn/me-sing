"""CLI tool to audit the offline Karaoke Studio and single-file enhancement DSP pipelines."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal, cast

from backend.schemas import EnhanceInputType, ScaleMode
from backend.services import (
    KARAOKE_SAMPLE_RATE,
    analyze_backing_track,
    convert_to_beat_wav_48k24,
    normalize_key_name,
    run_karaoke_enhancement_pipeline,
    run_single_file_enhancement_pipeline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run and audit the transparent vocal enhancement pipeline.",
    )
    parser.add_argument("--beat", type=Path, default=None, help="Path to backing track audio file")
    parser.add_argument("--vocal", type=Path, default=None, help="Path to raw vocal recording")
    parser.add_argument(
        "--single-file",
        type=Path,
        default=None,
        help="Path to standalone recording (.m4a/.mp3/.wav/.ogg/.flac) to enhance",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["auto", "vocal_only", "mixed_with_music"],
        default="auto",
        help="Input mode for --single-file (default: auto)",
    )
    parser.add_argument(
        "--cleanup-strength",
        type=float,
        default=0.50,
        help="Background noise cleanup strength (0.0..1.0, default: 0.50)",
    )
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
        "--style",
        type=str,
        choices=["natural", "studio_pop", "warm_ballad", "acoustic"],
        default="natural",
        help="Pro vocal chain style preset (default: natural)",
    )
    parser.add_argument(
        "--shifter",
        type=str,
        choices=["rubberband", "parselmouth", "auto"],
        default="rubberband",
        help="Formant-preserving pitch shifter backend",
    )
    parser.add_argument("--mock-ai", action="store_true", help="Force DSP fallback separator (skip ML models)")
    args = parser.parse_args()

    if args.single_file is None and (args.beat is None or args.vocal is None):
        parser.error("Provide either --single-file OR both --beat and --vocal.")
    if args.single_file is not None and (args.beat is not None or args.vocal is not None):
        parser.error("Do not combine --single-file with --beat/--vocal.")
    return args


def _run_single_file_cli(args: argparse.Namespace, out_dir: Path) -> int:
    key_override = normalize_key_name(args.key) if args.key else None
    scale_override = cast(ScaleMode, args.scale) if args.scale else None

    def log_progress(stage: str, progress: float, message: str) -> None:
        print(f"[{int(progress * 100):3d}%] {stage}: {message}")

    result = run_single_file_enhancement_pipeline(
        input_path=args.single_file.resolve(),
        output_dir=out_dir,
        input_type=cast(EnhanceInputType, args.mode),
        key_override=key_override,
        scale_override=scale_override,
        correction_strength=args.strength,
        reverb_amount=args.reverb,
        vocal_gain_db=args.vocal_gain_db,
        vocal_style=cast(Literal["natural", "studio_pop", "warm_ballad", "acoustic"], args.style),
        background_cleanup_strength=args.cleanup_strength,
        shifter_backend=cast(Literal["rubberband", "parselmouth", "auto"], args.shifter),
        mock_ai=args.mock_ai,
        progress_cb=log_progress,
    )

    report = {
        "input_type_requested": result.input_type_requested,
        "resolved_mode": result.resolved_mode,
        "vocal_style": result.vocal_style,
        "duration_sec": result.duration_sec,
        "separation_backend": result.separation_backend,
        "detected_key": result.detected_key,
        "detected_scale": result.detected_scale,
        "key_used": result.key_used,
        "scale_used": result.scale_used,
        "tuning_offset_cents": result.tuning_offset_cents,
        "correction_strength": result.correction_strength,
        "reverb_amount": result.reverb_amount,
        "vocal_gain_db": result.vocal_gain_db,
        "background_cleanup_strength": result.background_cleanup_strength,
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

    print("\n--- Single-File Enhancement Audit Summary ---")
    print(f"Mode / Style   : {result.input_type_requested} -> {result.resolved_mode} ({result.vocal_style})")
    print(f"Separation     : {result.separation_backend}")
    print(
        f"Key/Scale      : detected={result.detected_key} {result.detected_scale}, "
        f"used={result.key_used} {result.scale_used} (tuning {result.tuning_offset_cents:+.1f} cents)"
    )
    print(f"Duration       : {result.duration_sec:.2f} s")
    print(
        f"Backends       : f0={result.pitch.f0_backend}, shifter={result.pitch.shifter_backend}, "
        f"denoise={result.denoise_backend} ({result.background_cleanup_strength:.2f}), fx={result.fx_backend}"
    )
    print(
        f"Notes          : {result.pitch.notes_detected} detected, {result.pitch.notes_corrected} corrected, "
        f"{result.pitch.notes_deadband_skipped} deadband-skipped"
    )
    print(
        f"Shift (cents)  : mean={result.pitch.mean_abs_shift_cents:.1f}, "
        f"max={result.pitch.max_abs_shift_cents:.1f}"
    )
    print(f"Mastering      : {result.integrated_lufs:.2f} LUFS, peak {result.true_peak_dbfs:.2f} dBTP")
    print(
        f"Outputs        : {result.final_mix_path}\n"
        f"                 {result.raw_mix_path}\n"
        f"                 {report_path}"
    )
    return 0


def main() -> int:
    args = parse_args()
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.single_file is not None:
        return _run_single_file_cli(args, out_dir)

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
        vocal_style=cast(Literal["natural", "studio_pop", "warm_ballad", "acoustic"], args.style),
        shifter_backend=cast(Literal["rubberband", "parselmouth", "auto"], args.shifter),
        background_cleanup_strength=args.cleanup_strength,
        progress_cb=log_progress,
    )

    report = {
        "analysis": asdict(analysis),
        "vocal_style": result.vocal_style,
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
    print(f"Style / BPM    : {result.vocal_style} / {analysis.bpm:.1f} BPM / {result.duration_sec:.2f} s")
    print(
        f"Backends       : f0={result.pitch.f0_backend}, shifter={result.pitch.shifter_backend}, "
        f"denoise={result.denoise_backend}, fx={result.fx_backend}"
    )
    print(
        f"Notes          : {result.pitch.notes_detected} detected, {result.pitch.notes_corrected} corrected, "
        f"{result.pitch.notes_deadband_skipped} deadband-skipped"
    )
    print(
        f"Shift (cents)  : mean={result.pitch.mean_abs_shift_cents:.1f}, "
        f"max={result.pitch.max_abs_shift_cents:.1f}"
    )
    print(f"Mastering      : {result.integrated_lufs:.2f} LUFS, peak {result.true_peak_dbfs:.2f} dBTP")
    print(
        f"Outputs        : {result.final_mix_path}\n"
        f"                 {result.raw_mix_path}\n"
        f"                 {report_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

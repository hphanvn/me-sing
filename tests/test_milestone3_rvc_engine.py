"""Milestone 3 strong-assertion tests: RVC v2 + RMVPE runtime, Solo chunking, Duet voice batching, and VRAM cleanup."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from backend.audio import (
    STANDARD_SAMPLE_RATE,
    LocalGPUEngine,
    MockEngine,
    VoiceModelSpec,
    load_audio_stereo_f32,
    render_duet_vocal,
    render_solo_vocal,
    save_wav_f32,
)
from backend.config import Settings, reset_settings
from backend.schemas import SegmentOut, SegmentVoiceAssignment


def _make_four_phrase_vocal(path: Path, sr: int = STANDARD_SAMPLE_RATE) -> tuple[int, list[tuple[int, int]]]:
    """Create an 8-second vocal stem with 4 distinct phrases."""
    total_sec = 8.0
    n = int(total_sec * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    audio = np.zeros((n, 2), dtype=np.float32)
    spans = [
        (int(0.2 * sr), int(1.6 * sr)),
        (int(2.2 * sr), int(3.6 * sr)),
        (int(4.2 * sr), int(5.6 * sr)),
        (int(6.2 * sr), int(7.6 * sr)),
    ]
    freqs = [140.0, 220.0, 150.0, 230.0]
    for (s, e), hz in zip(spans, freqs, strict=True):
        wave = 0.35 * np.sin(2.0 * np.pi * hz * t[s:e])
        audio[s:e, 0] = wave
        audio[s:e, 1] = wave
    save_wav_f32(path, audio, sr)
    return n, spans


@pytest.mark.asyncio
async def test_rvc_python_backend_voice_batching_and_exact_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_settings(
        Settings(
            data_dir=tmp_path / "data",
            mock_ai=False,
            rvc_f0_method="rmvpe",
            rvc_cli_cmd=None,
        )
    )

    load_events: list[tuple[str, str]] = []
    unload_count = 0
    params_seen: list[dict[str, object]] = []

    class FakeRVCInference:
        def __init__(self, device: str = "cpu") -> None:
            self.device = device
            self.active_model = ""
            self.params: dict[str, object] = {}

        def load_model(self, model_path: str, version: str = "v2", index_path: str = "") -> None:
            assert version == "v2"
            self.active_model = model_path
            load_events.append((Path(model_path).name, Path(index_path).name if index_path else ""))

        def set_params(self, **kwargs: object) -> None:
            self.params = dict(kwargs)
            params_seen.append(dict(kwargs))

        def infer_file(self, input_path: str, output_path: str) -> None:
            data, _sr = sf.read(input_path, dtype="float32", always_2d=False)
            # Simulate RVC emitting 48 kHz with +19 sample drift and voice-specific gain
            gain = 0.8 if "voice_a" in self.active_model else 0.5
            drifted = np.concatenate([data * gain, np.zeros(19, dtype=np.float32)])
            sf.write(output_path, drifted, 48000, subtype="FLOAT")

        def unload_model(self) -> None:
            nonlocal unload_count
            unload_count += 1
            self.active_model = ""

    fake_pkg = types.ModuleType("rvc_python")
    fake_infer = types.ModuleType("rvc_python.infer")
    fake_infer.RVCInference = FakeRVCInference
    monkeypatch.setitem(sys.modules, "rvc_python", fake_pkg)
    monkeypatch.setitem(sys.modules, "rvc_python.infer", fake_infer)

    orig_find_spec = importlib.util.find_spec

    def _patched_find_spec(name: str, package: str | None = None) -> object:
        if name == "rvc_python":
            return object()
        return orig_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _patched_find_spec)

    vocals_dry = tmp_path / "vocals_dry.wav"
    expected_samples, spans = _make_four_phrase_vocal(vocals_dry)
    cache_dir = tmp_path / "cache"

    v_a_pth = tmp_path / "voice_a.pth"
    v_a_idx = tmp_path / "voice_a.index"
    v_b_pth = tmp_path / "voice_b.pth"
    v_a_pth.write_bytes(b"RVC_V2_A")
    v_a_idx.write_bytes(b"FAISS_A")
    v_b_pth.write_bytes(b"RVC_V2_B")

    # Alternating A / B / A / B across 4 phrases -> voice batching must load each voice ONCE!
    voice_order = ["voice_a", "voice_b", "voice_a", "voice_b"]
    segments = [
        SegmentOut(
            id=f"seg_{i}",
            project_id="proj_m3",
            idx=i,
            start_sec=s / float(STANDARD_SAMPLE_RATE),
            end_sec=e / float(STANDARD_SAMPLE_RATE),
            start_sample=s,
            end_sample=e,
            median_f0_hz=180.0,
            mode="single",
            voices=[
                SegmentVoiceAssignment(
                    voice_id=vid,
                    pitch_shift=-2 if vid == "voice_a" else 3,
                    index_rate=0.65,
                    protect=0.33,
                )
            ],
            stereo_spread=0.25,
        )
        for i, ((s, e), vid) in enumerate(zip(spans, voice_order, strict=True))
    ]
    voice_lookup = {
        "voice_a": (v_a_pth, v_a_idx, 0.25),
        "voice_b": (v_b_pth, None, 0.25),
    }

    engine = LocalGPUEngine()
    out_path = await render_duet_vocal(
        project_id="proj_m3",
        vocals_dry_path=vocals_dry,
        cache_dir=cache_dir,
        segments=segments,
        voice_lookup=voice_lookup,
        key_shift=0,
        engine=engine,
    )

    # Voice A loaded ONCE (with index), Voice B loaded ONCE (without index) -> 2 loads total, not 4!
    assert load_events == [
        ("voice_a.pth", "voice_a.index"),
        ("voice_b.pth", ""),
    ]
    assert unload_count >= 2
    assert len(params_seen) == 4
    assert all(p["f0method"] == "rmvpe" for p in params_seen)
    assert params_seen[0]["index_rate"] == 0.65
    assert params_seen[2]["index_rate"] == 0.0  # voice_b has no .index file

    stitched, sr = load_audio_stereo_f32(out_path)
    assert sr == STANDARD_SAMPLE_RATE
    assert stitched.shape == (expected_samples, 2)
    assert not np.any(np.isnan(stitched))
    # Verify every phrase region contains real audio anchored at its exact sample range
    for s, e in spans:
        rms = float(np.sqrt(np.mean(stitched[s + 3000 : e - 3000] ** 2)))
        assert rms > 0.01


def test_rvc_cli_cmd_subprocess_backend(tmp_path: Path) -> None:
    cli_script = tmp_path / "fake_applio.py"
    cli_script.write_text(
        """
import argparse, soundfile as sf, numpy as np
p = argparse.ArgumentParser()
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
p.add_argument("--pth", required=True)
p.add_argument("--pitch", type=int, required=True)
p.add_argument("--f0", required=True)
args = p.parse_args()
assert args.f0 == "rmvpe"
assert args.pitch == 4
data, sr = sf.read(args.input, dtype="float32")
sf.write(args.output, (data * 0.75).astype(np.float32), sr, subtype="FLOAT")
""".strip(),
        encoding="utf-8",
    )

    reset_settings(
        Settings(
            data_dir=tmp_path / "data",
            mock_ai=False,
            rvc_f0_method="rmvpe",
            rvc_cli_cmd=(
                f"{sys.executable} {cli_script} "
                "--input {input} --output {output} --pth {pth} --pitch {pitch} --f0 {f0_method}"
            ),
        )
    )

    pth = tmp_path / "applio_voice.pth"
    pth.write_bytes(b"APPLIO_WEIGHTS")
    n = STANDARD_SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / float(STANDARD_SAMPLE_RATE)
    mono = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    engine = LocalGPUEngine()
    spec = VoiceModelSpec(voice_id="applio", pth_path=pth, index_path=None, pitch_shift=4)
    out = engine.convert_vocal(mono, STANDARD_SAMPLE_RATE, spec)

    assert out.shape == (n,)
    assert np.allclose(out, mono * 0.75, atol=1e-4)


@pytest.mark.asyncio
async def test_solo_continuous_overlap_add_chunking_seamless(tmp_path: Path) -> None:
    # Force chunking: solo_chunk_seconds=10.0 on a 13s smooth sine vocal
    reset_settings(
        Settings(
            data_dir=tmp_path / "data",
            mock_ai=True,
            solo_chunk_seconds=10.0,
        )
    )
    sr = STANDARD_SAMPLE_RATE
    n = 13 * sr
    t = np.arange(n, dtype=np.float32) / float(sr)
    wave = (0.35 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    vocals_dry = tmp_path / "long_vocal.wav"
    save_wav_f32(vocals_dry, np.stack([wave, wave], axis=-1), sr)

    pth = tmp_path / "solo.pth"
    pth.write_bytes(b"WEIGHTS")
    engine = MockEngine()
    spec = VoiceModelSpec(voice_id="solo_v", pth_path=pth, index_path=None, pitch_shift=0)

    out_path = await render_solo_vocal(
        project_id="proj_chunk",
        vocals_dry_path=vocals_dry,
        cache_dir=tmp_path / "cache",
        voice_spec=spec,
        key_shift=0,
        engine=engine,
    )
    converted, out_sr = load_audio_stereo_f32(out_path)
    assert out_sr == sr
    assert converted.shape == (n, 2)
    assert not np.any(np.isnan(converted))
    # Verify smooth overlap-add transition near 9.5s-10.0s (no click/spike > 0.15 sample jump)
    seam = converted[int(9.4 * sr) : int(10.1 * sr), 0]
    max_step = float(np.max(np.abs(np.diff(seam))))
    assert max_step < 0.15


def test_rvc_runtime_error_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reset_settings(Settings(data_dir=tmp_path / "data", mock_ai=False, rvc_cli_cmd=None))
    engine = LocalGPUEngine()
    mono = np.zeros(STANDARD_SAMPLE_RATE // 2, dtype=np.float32)

    # 1. Missing .pth raises FileNotFoundError
    missing_spec = VoiceModelSpec(
        voice_id="missing",
        pth_path=tmp_path / "does_not_exist.pth",
        index_path=None,
    )
    with pytest.raises(FileNotFoundError, match="missing or empty"):
        engine.convert_vocal(mono, STANDARD_SAMPLE_RATE, missing_spec)

    # 2. Existing .pth with no RVC runtime installed raises actionable RuntimeError
    pth = tmp_path / "valid.pth"
    pth.write_bytes(b"WEIGHTS")
    orig_find_spec = importlib.util.find_spec

    def _no_rvc(name: str, package: str | None = None) -> object:
        if name in ("rvc_python", "rvc_inferpy"):
            return None
        return orig_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _no_rvc)
    spec = VoiceModelSpec(voice_id="ok", pth_path=pth, index_path=None)
    with pytest.raises(RuntimeError, match="rvc-python"):
        engine.convert_vocal(mono, STANDARD_SAMPLE_RATE, spec)

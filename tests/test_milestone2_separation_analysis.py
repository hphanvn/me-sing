"""Milestone 2 strong-assertion tests: audio-separator integration, stem caching, and pYIN vocal analysis."""

from __future__ import annotations

import io
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from httpx import ASGITransport, AsyncClient

from backend.audio import (
    STANDARD_SAMPLE_RATE,
    LocalGPUEngine,
    analyze_vocals,
    load_audio_stereo_f32,
    run_stem_separation,
    save_wav_f32,
    suggest_pitch_shift,
)
from backend.config import Settings, reset_settings
from backend.db import init_db
from backend.main import create_app
from backend.workers import get_job_runner


def _make_vibrato_vocal_song(path: Path, sr: int = STANDARD_SAMPLE_RATE) -> int:
    """Create a 12s vocal stem with vibrato, harmonics, a 0.75s micro-pause, and a 1.5s verse break."""
    n = int(12.0 * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    audio = np.zeros((n, 2), dtype=np.float32)

    def _sing(start_s: float, end_s: float, base_hz: float) -> None:
        s, e = int(start_s * sr), int(end_s * sr)
        tt = t[s:e]
        # Subtle 5 Hz vibrato (±1.2% frequency modulation) + 2nd/3rd harmonics
        phase = 2.0 * np.pi * base_hz * (tt + 0.002 * np.sin(2.0 * np.pi * 5.0 * tt))
        wave = 0.35 * np.sin(phase) + 0.18 * np.sin(2.0 * phase) + 0.08 * np.sin(3.0 * phase)
        audio[s:e, 0] = wave
        audio[s:e, 1] = wave

    # Verse 1 (male ~128 Hz): 0.4s-2.2s, 0.75s micro-pause (<1.2s), 2.95s-5.2s -> should merge into 1 musical phrase!
    _sing(0.4, 2.2, 128.0)
    _sing(2.95, 5.2, 128.0)

    # Real verse break: 5.2s - 6.8s (1.6s > 1.2s) -> must NOT merge!

    # Verse 2 (female ~235 Hz): 6.8s - 11.4s -> distinct second phrase!
    _sing(6.8, 11.4, 235.0)

    save_wav_f32(path, audio, sr)
    return n


def test_pyin_vocal_analyzer_vibrato_f0_and_micro_pause_merging(tmp_path: Path) -> None:
    wav = tmp_path / "vibrato_duet.wav"
    _make_vibrato_vocal_song(wav)

    result = analyze_vocals(wav)
    assert len(result.phrases) == 2

    p1, p2 = result.phrases[0], result.phrases[1]
    # Phrase 1 merged across 0.75s micro-pause (spans ~0.36s to ~5.24s)
    assert p1.start_sec <= 0.45
    assert p1.end_sec >= 5.15
    assert p1.median_f0_hz is not None
    assert 122.0 <= p1.median_f0_hz <= 134.0

    # Phrase 2 separated cleanly after 1.6s silence (spans ~6.76s to ~11.44s)
    assert p2.start_sec >= 6.7
    assert p2.end_sec >= 11.3
    assert p2.median_f0_hz is not None
    assert 227.0 <= p2.median_f0_hz <= 243.0

    # Auto-pitch suggestion from female phrase (~235 Hz) to male_low voice (120 Hz) ~ -12..-10 st
    shift = suggest_pitch_shift(p2.median_f0_hz, 120.0)
    assert -12 <= shift <= -10


@pytest.mark.asyncio
async def test_local_gpu_engine_audio_separator_integration_and_caching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = reset_settings(
        Settings(
            data_dir=tmp_path / "data",
            mock_ai=False,
            separator_model="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            dereverb_model="UVR-DeEcho-DeReverb.pth",
        )
    )

    loaded_models: list[str] = []
    captured_dirs: list[str] = []

    class FakeSeparator:
        def __init__(
            self,
            *,
            model_file_dir: str,
            output_dir: str,
            output_format: str,
            sample_rate: int,
        ) -> None:
            assert output_format == "WAV"
            assert sample_rate == STANDARD_SAMPLE_RATE
            captured_dirs.append(model_file_dir)
            self.output_dir = Path(output_dir)
            self.active_model = ""

        def load_model(self, model_filename: str) -> None:
            self.active_model = model_filename
            loaded_models.append(model_filename)

        def separate(self, audio_file_path: str) -> list[str]:
            data, sr = sf.read(audio_file_path, dtype="float32", always_2d=True)
            # Simulate a model returning 48 kHz audio with +13 samples drift to verify exact standardization
            drift = np.zeros((13, 2), dtype=np.float32)
            drifted = np.concatenate([data, drift], axis=0)
            if "roformer" in self.active_model.lower():
                v_name = "input_(Vocals)_roformer.wav"
                i_name = "input_(Instrumental)_roformer.wav"
                sf.write(str(self.output_dir / v_name), drifted * 0.6, sr, subtype="FLOAT")
                sf.write(str(self.output_dir / i_name), drifted * 0.4, sr, subtype="FLOAT")
                return [v_name, i_name]
            dry_name = "vocals_raw_(No Reverb)_uvr.wav"
            wet_name = "vocals_raw_(Reverb)_uvr.wav"
            sf.write(str(self.output_dir / dry_name), drifted * 0.85, sr, subtype="FLOAT")
            sf.write(str(self.output_dir / wet_name), drifted * 0.15, sr, subtype="FLOAT")
            return [dry_name, wet_name]

    fake_pkg = types.ModuleType("audio_separator")
    fake_sub = types.ModuleType("audio_separator.separator")
    fake_sub.Separator = FakeSeparator
    monkeypatch.setitem(sys.modules, "audio_separator", fake_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sub)

    src = tmp_path / "real_song.wav"
    expected_samples = _make_vibrato_vocal_song(src)
    stems_dir = tmp_path / "project_stems"

    engine = LocalGPUEngine()
    vram_cleanups = 0
    orig_cleanup = engine.cleanup_vram

    def _tracked_cleanup() -> None:
        nonlocal vram_cleanups
        vram_cleanups += 1
        orig_cleanup()

    monkeypatch.setattr(engine, "cleanup_vram", _tracked_cleanup)

    # First run executes RoFormer + UVR DeReverb sequentially with VRAM cleanup
    res1 = await run_stem_separation(src, stems_dir, engine)
    assert loaded_models == [
        "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "UVR-DeEcho-DeReverb.pth",
    ]
    assert all(d == str(settings.models_dir) for d in captured_dirs)
    assert vram_cleanups >= 2
    assert res1.total_samples == expected_samples

    dry, sr_dry = load_audio_stereo_f32(res1.vocals_dry_path)
    inst, sr_inst = load_audio_stereo_f32(res1.instrumental_path)
    assert sr_dry == STANDARD_SAMPLE_RATE
    assert sr_inst == STANDARD_SAMPLE_RATE
    assert dry.shape == (expected_samples, 2)
    assert inst.shape == (expected_samples, 2)

    # Second run MUST hit stem cache (0 additional model loads!)
    res2 = await run_stem_separation(src, stems_dir, engine)
    assert res2.total_samples == expected_samples
    assert len(loaded_models) == 2


@pytest.mark.asyncio
async def test_health_capabilities_and_reanalyze_uses_cached_stems(tmp_path: Path) -> None:
    reset_settings(Settings(data_dir=tmp_path / "data", mock_ai=True))
    await init_db()
    app = create_app()

    wav_path = tmp_path / "duet.wav"
    _make_vibrato_vocal_song(wav_path)
    buf = io.BytesIO(wav_path.read_bytes())

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        health = (await client.get("/api/health")).json()
        assert health["librosa_available"] is True
        assert health["separator_model"] == "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
        assert health["dereverb_model"] == "UVR-DeEcho-DeReverb.pth"

        up = await client.post(
            "/api/projects",
            files={"file": ("vibrato.wav", buf.getvalue(), "audio/wav")},
        )
        assert up.status_code == 201
        project_id = up.json()["project"]["id"]
        await get_job_runner().wait_all()

        # Mutate segments manually, then call /reanalyze to regenerate from cached vocals_dry.wav
        detail_before = (await client.get(f"/api/projects/{project_id}")).json()
        assert len(detail_before["segments"]) == 2
        seg_id = detail_before["segments"][0]["id"]
        await client.patch(
            f"/api/projects/{project_id}/segments/{seg_id}",
            json={"mode": "mute"},
        )

        reanalyzed = await client.post(f"/api/projects/{project_id}/reanalyze")
        assert reanalyzed.status_code == 200
        body = reanalyzed.json()
        assert len(body["segments"]) == 2
        assert all(s["mode"] == "original" for s in body["segments"])
        assert body["median_f0_hz"] is not None

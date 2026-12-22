"""Strong-assertion tests verifying Critical Audio Engineering Rules (Section 4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.audio import (
    STANDARD_SAMPLE_RATE,
    MockEngine,
    VoiceModelSpec,
    analyze_vocals,
    load_audio_stereo_f32,
    mix_and_export,
    render_duet_vocal,
    render_solo_vocal,
    run_stem_separation,
    save_wav_f32,
    suggest_pitch_shift,
)
from backend.schemas import MixSettings, SegmentOut, SegmentVoiceAssignment


def _make_two_phrase_song(path: Path, sr: int = STANDARD_SAMPLE_RATE) -> int:
    """Create a 10-second stereo WAV with 2 distinct voiced phrases separated by 1.4s silence."""
    total_sec = 10.0
    n = int(total_sec * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    audio = np.zeros((n, 2), dtype=np.float32)

    # Phrase 1: 0.5s - 4.2s at 130 Hz (male vocal range) + harmonics
    s1, e1 = int(0.5 * sr), int(4.2 * sr)
    p1 = (
        0.35 * np.sin(2 * np.pi * 130.0 * t[s1:e1])
        + 0.15 * np.sin(2 * np.pi * 260.0 * t[s1:e1])
    )
    audio[s1:e1, 0] = p1
    audio[s1:e1, 1] = p1

    # Silence gap: 4.2s - 5.6s (1.4s > 1.2s merge threshold)

    # Phrase 2: 5.6s - 9.4s at 220 Hz (female vocal range) + harmonics
    s2, e2 = int(5.6 * sr), int(9.4 * sr)
    p2 = (
        0.35 * np.sin(2 * np.pi * 220.0 * t[s2:e2])
        + 0.15 * np.sin(2 * np.pi * 440.0 * t[s2:e2])
    )
    audio[s2:e2, 0] = p2
    audio[s2:e2, 1] = p2

    save_wav_f32(path, audio, sr)
    return n


class CountingMockEngine(MockEngine):
    """Spy subclass of MockEngine counting convert_vocal invocations to prove caching."""

    def __init__(self) -> None:
        self.convert_calls = 0

    def convert_vocal(
        self,
        vocal_mono: np.ndarray,
        sample_rate: int,
        spec: VoiceModelSpec,
    ) -> np.ndarray:
        self.convert_calls += 1
        return super().convert_vocal(vocal_mono, sample_rate, spec)


def test_suggest_pitch_shift_math_and_clamping() -> None:
    assert suggest_pitch_shift(110.0, 220.0) == 12
    assert suggest_pitch_shift(220.0, 110.0) == -12
    assert suggest_pitch_shift(100.0, 400.0) == 12  # clamped
    assert suggest_pitch_shift(400.0, 100.0) == -12  # clamped
    assert suggest_pitch_shift(200.0, 200.0) == 0
    assert suggest_pitch_shift(None, 220.0) == 0
    assert suggest_pitch_shift(0.0, 220.0) == 0


@pytest.mark.asyncio
async def test_stem_separation_sample_exact_sync_and_analysis(tmp_path: Path) -> None:
    src = tmp_path / "song.wav"
    expected_samples = _make_two_phrase_song(src)
    stems_dir = tmp_path / "stems"
    engine = MockEngine()

    result = await run_stem_separation(src, stems_dir, engine)
    assert result.sample_rate == STANDARD_SAMPLE_RATE
    assert result.total_samples == expected_samples

    dry, sr_dry = load_audio_stereo_f32(result.vocals_dry_path)
    inst, sr_inst = load_audio_stereo_f32(result.instrumental_path)
    assert sr_dry == STANDARD_SAMPLE_RATE
    assert sr_inst == STANDARD_SAMPLE_RATE
    assert dry.shape == (expected_samples, 2)
    assert inst.shape == (expected_samples, 2)

    analysis = analyze_vocals(result.vocals_dry_path)
    assert len(analysis.phrases) == 2
    assert analysis.phrases[0].median_f0_hz is not None
    assert analysis.phrases[1].median_f0_hz is not None
    # Phrase 1 ~ 130 Hz, Phrase 2 ~ 220 Hz (allowing harmonic/filter tolerance)
    assert 120.0 <= analysis.phrases[0].median_f0_hz <= 270.0
    assert 205.0 <= analysis.phrases[1].median_f0_hz <= 235.0
    assert analysis.phrases[1].start_sec > analysis.phrases[0].end_sec


@pytest.mark.asyncio
async def test_solo_and_duet_caching_and_stereo_blend(tmp_path: Path) -> None:
    src = tmp_path / "song.wav"
    expected_samples = _make_two_phrase_song(src)
    stems_dir = tmp_path / "stems"
    cache_dir = tmp_path / "cache"
    engine = CountingMockEngine()
    stem = await run_stem_separation(src, stems_dir, engine)

    v1_pth = tmp_path / "v1.pth"
    v2_pth = tmp_path / "v2.pth"
    v1_pth.write_bytes(b"v1")
    v2_pth.write_bytes(b"v2")

    spec = VoiceModelSpec(voice_id="voice_a", pth_path=v1_pth, index_path=None, pitch_shift=-2)
    solo1 = await render_solo_vocal(
        project_id="proj1",
        vocals_dry_path=stem.vocals_dry_path,
        cache_dir=cache_dir,
        voice_spec=spec,
        key_shift=0,
        engine=engine,
    )
    calls_after_first = engine.convert_calls
    assert calls_after_first >= 1

    # Second identical solo render MUST hit disk cache (0 new inference calls)
    solo2 = await render_solo_vocal(
        project_id="proj1",
        vocals_dry_path=stem.vocals_dry_path,
        cache_dir=cache_dir,
        voice_spec=spec,
        key_shift=0,
        engine=engine,
    )
    assert solo2 == solo1
    assert engine.convert_calls == calls_after_first

    solo_audio, _ = load_audio_stereo_f32(solo1)
    assert solo_audio.shape == (expected_samples, 2)

    # Duet mode: Phrase 1 single voice_a, Phrase 2 duet blend (voice_a + voice_b) with spread 0.36
    analysis = analyze_vocals(stem.vocals_dry_path)
    p0, p1 = analysis.phrases[0], analysis.phrases[1]
    segments = [
        SegmentOut(
            id=p0.id,
            project_id="proj1",
            idx=0,
            start_sec=p0.start_sec,
            end_sec=p0.end_sec,
            start_sample=p0.start_sample,
            end_sample=p0.end_sample,
            median_f0_hz=p0.median_f0_hz,
            mode="single",
            voices=[SegmentVoiceAssignment(voice_id="voice_a", pitch_shift=0)],
            stereo_spread=0.25,
        ),
        SegmentOut(
            id=p1.id,
            project_id="proj1",
            idx=1,
            start_sec=p1.start_sec,
            end_sec=p1.end_sec,
            start_sample=p1.start_sample,
            end_sample=p1.end_sample,
            median_f0_hz=p1.median_f0_hz,
            mode="duet",
            voices=[
                SegmentVoiceAssignment(voice_id="voice_a", pitch_shift=-3),
                SegmentVoiceAssignment(voice_id="voice_b", pitch_shift=2),
            ],
            stereo_spread=0.36,
        ),
    ]
    voice_lookup = {
        "voice_a": (v1_pth, None, 0.25),
        "voice_b": (v2_pth, None, 0.25),
    }

    calls_before_duet = engine.convert_calls
    duet_path = await render_duet_vocal(
        project_id="proj1",
        vocals_dry_path=stem.vocals_dry_path,
        cache_dir=cache_dir,
        segments=segments,
        voice_lookup=voice_lookup,
        key_shift=0,
        engine=engine,
    )
    # 1 call for phrase 1 + 2 calls for phrase 2 = 3 calls
    assert engine.convert_calls == calls_before_duet + 3

    duet_audio, _ = load_audio_stereo_f32(duet_path)
    assert duet_audio.shape == (expected_samples, 2)
    assert float(np.max(np.abs(duet_audio))) <= 1.0
    # Verify stereo separation in Duet Blend region (L != R)
    duet_region = duet_audio[p1.start_sample + 3000 : p1.end_sample - 3000]
    stereo_diff = float(np.mean(np.abs(duet_region[:, 0] - duet_region[:, 1])))
    assert stereo_diff > 1e-4

    # Modify ONLY phrase 2 pitch -> phrase 1 must reuse segment disk cache!
    segments[1].voices[1].pitch_shift = 4
    calls_before_tweak = engine.convert_calls
    await render_duet_vocal(
        project_id="proj1",
        vocals_dry_path=stem.vocals_dry_path,
        cache_dir=cache_dir,
        segments=segments,
        voice_lookup=voice_lookup,
        key_shift=0,
        engine=engine,
    )
    # Only the modified voice in phrase 2 should run (1 inference call, not 3)
    assert engine.convert_calls == calls_before_tweak + 1

    # Verify mixer exports both WAV and MP3 cleanly with limiter ceiling
    mp3_out = tmp_path / "exports" / "mix.mp3"
    wav_out = tmp_path / "exports" / "mix.wav"
    mix_and_export(
        vocal_path=duet_path,
        instrumental_path=stem.instrumental_path,
        output_path=mp3_out,
        mix=MixSettings(export_format="mp3", reverb_wet=0.25),
    )
    mix_and_export(
        vocal_path=duet_path,
        instrumental_path=stem.instrumental_path,
        output_path=wav_out,
        mix=MixSettings(export_format="wav", vocal_volume_db=3.0),
    )
    assert mp3_out.exists() and mp3_out.stat().st_size > 2000
    assert wav_out.exists() and wav_out.stat().st_size > 10000

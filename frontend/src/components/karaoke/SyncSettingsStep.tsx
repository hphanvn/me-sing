import { Activity, Loader2, Play, Sparkles, Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import type { RecordingResult } from "../../hooks/useWavRecorder";
import type { KaraokeTrackInfo, VocalStyle } from "../../types";
import { detectBeepCalibrationOffsetMs, findLoudestWindowStartSec } from "../../utils/audioSync";
import { FineTuneDisclosure, VOCAL_STYLE_PRESETS, VocalStylePicker } from "./StudioControls";

interface SyncSettingsStepProps {
  track: KaraokeTrackInfo;
  recording: RecordingResult;
  isActive?: boolean;
  latencyOffsetMs: number;
  vocalStyle: VocalStyle;
  correctionStrength: number;
  reverbAmount: number;
  vocalGainDb: number;
  onChangeParams: (next: {
    latencyOffsetMs?: number;
    vocalStyle?: VocalStyle;
    correctionStrength?: number;
    reverbAmount?: number;
    vocalGainDb?: number;
  }) => void;
  onProcess: () => void;
  submitting: boolean;
  t: Record<string, string>;
}

export function SyncSettingsStep({
  track,
  recording,
  isActive = true,
  latencyOffsetMs,
  vocalStyle,
  correctionStrength,
  reverbAmount,
  vocalGainDb,
  onChangeParams,
  onProcess,
  submitting,
  t,
}: SyncSettingsStepProps) {
  const waveContainerRef = useRef<HTMLDivElement | null>(null);
  const waveSurferRef = useRef<WaveSurfer | null>(null);
  const previewCtxRef = useRef<AudioContext | null>(null);
  const beatSrcRef = useRef<AudioBufferSourceNode | null>(null);
  const vocalSrcRef = useRef<AudioBufferSourceNode | null>(null);
  const beatBufRef = useRef<AudioBuffer | null>(null);
  const vocalBufRef = useRef<AudioBuffer | null>(null);

  const [isPreviewing, setIsPreviewing] = useState(false);
  const [loadingBuffers, setLoadingBuffers] = useState(false);
  const [calibrating, setCalibrating] = useState(false);
  const [calibrationNote, setCalibrationNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!waveContainerRef.current) return undefined;
    const readPalette = () => {
      const style = getComputedStyle(document.documentElement);
      return {
        waveColor: style.getPropertyValue("--waveform-base").trim() || "#484d5b",
        progressColor: style.getPropertyValue("--waveform-progress").trim() || "#e68e5c",
        cursorColor: style.getPropertyValue("--ink-primary").trim() || "#f4f2ee",
      };
    };
    const ws = WaveSurfer.create({
      container: waveContainerRef.current,
      height: 76,
      ...readPalette(),
      barWidth: 2,
      barGap: 2,
      barRadius: 2,
      normalize: true,
      url: recording.objectUrl,
    });
    waveSurferRef.current = ws;

    const observer = new MutationObserver(() => {
      ws.setOptions(readPalette());
    });
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });

    return () => {
      observer.disconnect();
      ws.destroy();
      waveSurferRef.current = null;
    };
  }, [recording.objectUrl]);

  const stopPreview = useCallback(() => {
    try {
      beatSrcRef.current?.stop();
      vocalSrcRef.current?.stop();
    } catch {
      // sources already stopped
    }
    beatSrcRef.current = null;
    vocalSrcRef.current = null;
    if (previewCtxRef.current) {
      void previewCtxRef.current.close();
      previewCtxRef.current = null;
    }
    setIsPreviewing(false);
  }, []);

  const calStreamRef = useRef<MediaStream | null>(null);
  const calCtxRef = useRef<AudioContext | null>(null);
  const calNodeRef = useRef<AudioWorkletNode | null>(null);
  const calTimerRef = useRef<number | null>(null);
  const calGenRef = useRef(0);

  const stopCalibration = useCallback(() => {
    calGenRef.current += 1;
    if (calTimerRef.current !== null) {
      window.clearTimeout(calTimerRef.current);
      calTimerRef.current = null;
    }
    try {
      calNodeRef.current?.port.close();
      calNodeRef.current?.disconnect();
    } catch {
      // already detached
    }
    calNodeRef.current = null;
    calStreamRef.current?.getTracks().forEach((tr) => tr.stop());
    calStreamRef.current = null;
    if (calCtxRef.current) {
      void calCtxRef.current.close().catch(() => {});
      calCtxRef.current = null;
    }
    setCalibrating(false);
  }, []);

  useEffect(() => {
    return () => {
      stopPreview();
      stopCalibration();
    };
  }, [stopCalibration, stopPreview]);

  useEffect(() => {
    if (!isActive) {
      stopPreview();
      stopCalibration();
    }
  }, [isActive, stopCalibration, stopPreview]);

  useEffect(() => {
    beatBufRef.current = null;
  }, [track.beat_preview_url]);

  useEffect(() => {
    vocalBufRef.current = null;
  }, [recording.objectUrl]);

  const ensureBuffers = async (ctx: AudioContext): Promise<{ beat: AudioBuffer; vocal: AudioBuffer }> => {
    if (beatBufRef.current && vocalBufRef.current) {
      return { beat: beatBufRef.current, vocal: vocalBufRef.current };
    }
    setLoadingBuffers(true);
    try {
      const [beatRes, vocalArr] = await Promise.all([
        fetch(track.beat_preview_url),
        recording.wavBlob.arrayBuffer(),
      ]);
      if (!beatRes.ok) throw new Error("Could not load backing track preview.");
      const beatArr = await beatRes.arrayBuffer();
      const [beat, vocal] = await Promise.all([
        ctx.decodeAudioData(beatArr),
        ctx.decodeAudioData(vocalArr),
      ]);
      beatBufRef.current = beat;
      vocalBufRef.current = vocal;
      return { beat, vocal };
    } finally {
      setLoadingBuffers(false);
    }
  };

  const handleTogglePreview = async () => {
    if (isPreviewing) {
      stopPreview();
      return;
    }
    if (loadingBuffers) return;
    setError(null);
    const ctx = new AudioContext();
    previewCtxRef.current = ctx;
    try {
      const { beat, vocal } = await ensureBuffers(ctx);
      if (previewCtxRef.current !== ctx) return;

      const loopDur = Math.min(10.0, Math.min(beat.duration, vocal.duration));
      const loopStart = Math.max(
        0,
        Math.min(
          findLoudestWindowStartSec(recording.samples, recording.sampleRate, loopDur),
          Math.max(0, beat.duration - loopDur)
        )
      );

      // Build an aligned loopDur mono slice so both positive and negative latency offsets
      // match backend load_and_align_vocal sample-for-sample with zero drift across loops.
      const vRate = vocal.sampleRate;
      const loopSamples = Math.max(1, Math.round(loopDur * vRate));
      const beatStartSample = Math.round(loopStart * vRate);
      const shiftSamples = Math.round((latencyOffsetMs / 1000.0) * vRate);
      const vocalData = vocal.getChannelData(0);
      const alignedSlice = ctx.createBuffer(1, loopSamples, vRate);
      const outData = alignedSlice.getChannelData(0);
      for (let i = 0; i < loopSamples; i += 1) {
        const srcIdx = beatStartSample + i - shiftSamples;
        if (srcIdx >= 0 && srcIdx < vocalData.length) {
          outData[i] = vocalData[srcIdx];
        }
      }

      const startAt = ctx.currentTime + 0.05;
      const beatSrc = ctx.createBufferSource();
      beatSrc.buffer = beat;
      beatSrc.loop = true;
      beatSrc.loopStart = loopStart;
      beatSrc.loopEnd = Math.min(beat.duration, loopStart + loopDur);

      const beatGain = ctx.createGain();
      beatGain.gain.value = 0.72;
      beatSrc.connect(beatGain);
      beatGain.connect(ctx.destination);

      const vocalSrc = ctx.createBufferSource();
      vocalSrc.buffer = alignedSlice;
      vocalSrc.loop = true;
      vocalSrc.loopStart = 0;
      vocalSrc.loopEnd = loopSamples / vRate;

      const vocalGain = ctx.createGain();
      vocalGain.gain.value = Math.pow(10, vocalGainDb / 20);
      vocalSrc.connect(vocalGain);
      vocalGain.connect(ctx.destination);

      beatSrc.start(startAt, loopStart);
      vocalSrc.start(startAt, 0);

      beatSrcRef.current = beatSrc;
      vocalSrcRef.current = vocalSrc;
      setIsPreviewing(true);
    } catch (err) {
      if (previewCtxRef.current === ctx) {
        stopPreview();
        setError(err instanceof Error ? err.message : "Could not start sync preview.");
      } else {
        void ctx.close().catch(() => {});
      }
    }
  };

  const handleBeepCalibration = async () => {
    stopPreview();
    stopCalibration();
    const myCalGen = calGenRef.current;
    setError(null);
    setCalibrationNote("Listening for 3 calibration beeps — keep speakers/headphones audible near mic...");
    setCalibrating(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      if (calGenRef.current !== myCalGen) {
        stream.getTracks().forEach((tr) => tr.stop());
        return;
      }
      calStreamRef.current = stream;
      const ctx = new AudioContext({ sampleRate: 48000 });
      calCtxRef.current = ctx;
      await ctx.audioWorklet.addModule("/wav-recorder-worklet.js");
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      if (calGenRef.current !== myCalGen || calCtxRef.current !== ctx) {
        stream.getTracks().forEach((tr) => tr.stop());
        void ctx.close().catch(() => {});
        return;
      }
      const src = ctx.createMediaStreamSource(stream);
      const node = new AudioWorkletNode(ctx, "wav-recorder-processor");
      calNodeRef.current = node;
      const chunks: Float32Array[] = [];
      node.port.onmessage = (evt: MessageEvent<{ samples?: Float32Array }>) => {
        if (evt.data?.samples) chunks.push(evt.data.samples);
      };
      const sink = ctx.createGain();
      sink.gain.value = 0;
      src.connect(node);
      node.connect(sink);
      sink.connect(ctx.destination);

      const beepTimes = [0.4, 0.9, 1.4];
      const base = ctx.currentTime;
      for (const bt of beepTimes) {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.frequency.value = 1200;
        gain.gain.setValueAtTime(0.0, base + bt);
        gain.gain.linearRampToValueAtTime(0.45, base + bt + 0.004);
        gain.gain.exponentialRampToValueAtTime(0.001, base + bt + 0.05);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(base + bt);
        osc.stop(base + bt + 0.06);
      }

      await new Promise<void>((resolve) => {
        calTimerRef.current = window.setTimeout(resolve, 2000);
      });
      calTimerRef.current = null;
      if (calGenRef.current !== myCalGen || calCtxRef.current !== ctx) return;

      let total = 0;
      for (const c of chunks) total += c.length;
      const merged = new Float32Array(total);
      let pos = 0;
      for (const c of chunks) {
        merged.set(c, pos);
        pos += c.length;
      }
      const detected = detectBeepCalibrationOffsetMs(merged, ctx.sampleRate, beepTimes);
      if (detected !== null) {
        onChangeParams({ latencyOffsetMs: detected });
        setCalibrationNote(`Detected round-trip offset: ${detected > 0 ? `+${detected}` : detected} ms`);
      } else {
        setCalibrationNote("Could not detect clear beeps. Adjust the slider manually while listening to the preview.");
      }
    } catch (err) {
      if (calGenRef.current === myCalGen) {
        setCalibrationNote(null);
        setError(err instanceof Error ? err.message : "Beep calibration failed.");
      }
    } finally {
      if (calGenRef.current === myCalGen) {
        stopCalibration();
      }
    }
  };

  const handleResetPreset = () => {
    const preset = VOCAL_STYLE_PRESETS.find((p) => p.id === vocalStyle) ?? VOCAL_STYLE_PRESETS[0];
    onChangeParams({
      correctionStrength: preset.defaultStrength,
      reverbAmount: preset.defaultReverb,
      vocalGainDb: 0,
    });
  };

  return (
    <section className="vs-card p-6 sm:p-7 space-y-6">
      {/* Section 1: Timing & Sync */}
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <div>
            <h2 className="text-base sm:text-lg font-semibold">{t.timingSyncHeading}</h2>
            <p className="text-xs font-mono tabular-nums" style={{ color: "var(--ink-muted)" }}>
              {track.title} · {recording.durationSec.toFixed(1)}s vocal take
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={calibrating}
              onClick={() => void handleBeepCalibration()}
              className="vs-btn-secondary px-3.5 py-2 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              {calibrating ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Activity className="w-3.5 h-3.5" />}
              {t.beepCalibrateBtn}
            </button>
            <button
              type="button"
              disabled={loadingBuffers}
              onClick={() => void handleTogglePreview()}
              className="vs-btn-secondary px-4 py-2 text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer"
            >
              {isPreviewing ? <Square className="w-3.5 h-3.5 fill-current" /> : <Play className="w-3.5 h-3.5" />}
              {isPreviewing ? t.stopPreviewBtn : t.loopPreviewBtn}
            </button>
          </div>
        </div>

        <div ref={waveContainerRef} className="vs-well px-3.5 py-2.5" />

        {calibrationNote && (
          <p className="text-xs" style={{ color: "var(--ink-secondary)" }}>
            {calibrationNote}
          </p>
        )}

        <div className="space-y-2">
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="karaoke-latency" className="font-medium" style={{ color: "var(--ink-secondary)" }}>
              {t.latencyOffsetLabel}
            </label>
            <span className="font-mono font-semibold tabular-nums">
              {latencyOffsetMs > 0 ? `+${latencyOffsetMs}` : latencyOffsetMs} ms
            </span>
          </div>
          <input
            id="karaoke-latency"
            type="range"
            min={-250}
            max={250}
            step={5}
            value={latencyOffsetMs}
            onChange={(e) => {
              if (isPreviewing) stopPreview();
              onChangeParams({ latencyOffsetMs: Number(e.target.value) });
            }}
            className="vs-range"
          />
          <div className="flex justify-between text-[11px] font-mono tabular-nums" style={{ color: "var(--ink-muted)" }}>
            <span>-250 ms (earlier)</span>
            <span>0 ms</span>
            <span>+250 ms (later)</span>
          </div>
        </div>
      </div>

      {/* Section 2: Vocal Finish & Progressive Disclosure */}
      <div className="border-t pt-6 space-y-5" style={{ borderColor: "var(--border-hairline)" }}>
        <VocalStylePicker
          value={vocalStyle}
          onSelect={(preset) =>
            onChangeParams({
              vocalStyle: preset.id,
              correctionStrength: preset.defaultStrength,
              reverbAmount: preset.defaultReverb,
            })
          }
          t={t}
        />

        <FineTuneDisclosure
          idPrefix="karaoke"
          vocalStyle={vocalStyle}
          correctionStrength={correctionStrength}
          reverbAmount={reverbAmount}
          vocalGainDb={vocalGainDb}
          onChangeCorrection={(val) => onChangeParams({ correctionStrength: val })}
          onChangeReverb={(val) => onChangeParams({ reverbAmount: val })}
          onChangeGainDb={(val) => onChangeParams({ vocalGainDb: val })}
          onResetPreset={handleResetPreset}
          t={t}
        />

        {error && (
          <p role="alert" className="text-xs font-medium" style={{ color: "var(--danger)" }}>
            {error}
          </p>
        )}

        <div className="flex justify-end pt-1">
          <button
            type="button"
            disabled={submitting}
            onClick={() => {
              stopPreview();
              onProcess();
            }}
            className="vs-btn-primary px-6 py-2.5 text-sm inline-flex items-center gap-2 cursor-pointer"
          >
            {submitting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
            {t.processStudioBtn}
          </button>
        </div>
      </div>
    </section>
  );
}

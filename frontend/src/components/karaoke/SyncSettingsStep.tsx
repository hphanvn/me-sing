import { Activity, Loader2, Play, Sparkles, Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import type { RecordingResult } from "../../hooks/useWavRecorder";
import type { KaraokeTrackInfo } from "../../types";
import { detectBeepCalibrationOffsetMs, findLoudestWindowStartSec } from "../../utils/audioSync";

interface SyncSettingsStepProps {
  track: KaraokeTrackInfo;
  recording: RecordingResult;
  latencyOffsetMs: number;
  correctionStrength: number;
  reverbAmount: number;
  vocalGainDb: number;
  onChangeParams: (next: {
    latencyOffsetMs?: number;
    correctionStrength?: number;
    reverbAmount?: number;
    vocalGainDb?: number;
  }) => void;
  onProcess: () => void;
  submitting: boolean;
  t: Record<string, string>;
}

const PRESETS = [
  { key: "presetSubtle", value: 0.5 },
  { key: "presetNatural", value: 0.7 },
  { key: "presetPolished", value: 0.85 },
] as const;

export function SyncSettingsStep({
  track,
  recording,
  latencyOffsetMs,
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
    const style = getComputedStyle(document.documentElement);
    const ws = WaveSurfer.create({
      container: waveContainerRef.current,
      height: 76,
      waveColor: style.getPropertyValue("--waveform-base").trim() || "#444854",
      progressColor: style.getPropertyValue("--waveform-progress").trim() || "#e38b5b",
      cursorColor: style.getPropertyValue("--ink-primary").trim() || "#f3f2ef",
      barWidth: 2,
      barGap: 2,
      barRadius: 2,
      normalize: true,
      url: recording.objectUrl,
    });
    waveSurferRef.current = ws;
    return () => {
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
      if (previewCtxRef.current !== ctx) {
        return;
      }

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

  return (
    <div className="space-y-5">
      <section className="vs-card p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold tracking-tight">{t.karaokeStepSync}</h2>
            <p className="text-xs" style={{ color: "var(--ink-muted)" }}>
              {track.title} · {recording.durationSec.toFixed(1)}s raw vocal
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={calibrating}
              onClick={() => void handleBeepCalibration()}
              className="vs-btn-secondary px-3.5 py-2 text-xs font-medium inline-flex items-center gap-1.5"
            >
              {calibrating ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Activity className="w-3.5 h-3.5" />}
              {t.beepCalibrateBtn}
            </button>
            <button
              type="button"
              disabled={loadingBuffers}
              onClick={() => void handleTogglePreview()}
              className="vs-btn-secondary px-4 py-2 text-xs font-semibold inline-flex items-center gap-1.5"
            >
              {isPreviewing ? <Square className="w-3.5 h-3.5 fill-current" /> : <Play className="w-3.5 h-3.5" />}
              {isPreviewing ? t.stopPreviewBtn : t.loopPreviewBtn}
            </button>
          </div>
        </div>

        <div
          ref={waveContainerRef}
          className="w-full px-3 py-2 rounded-xl"
          style={{ backgroundColor: "var(--surface-soft)", border: "1px solid var(--border-hairline)" }}
        />

        {calibrationNote && (
          <p className="text-xs" style={{ color: "var(--ink-secondary)" }}>
            {calibrationNote}
          </p>
        )}

        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="karaoke-latency" className="font-medium" style={{ color: "var(--ink-secondary)" }}>
              {t.latencyOffsetLabel}
            </label>
            <span className="font-semibold tabular-nums">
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
            className="w-full"
          />
          <div className="flex justify-between text-[11px] tabular-nums" style={{ color: "var(--ink-muted)" }}>
            <span>-250 ms (earlier)</span>
            <span>0 ms</span>
            <span>+250 ms (later)</span>
          </div>
        </div>

        <div
          className="pt-4 border-t space-y-4"
          style={{ borderColor: "var(--border-hairline)" }}
        >
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium" style={{ color: "var(--ink-secondary)" }}>
                {t.tuningStrengthLabel}
              </span>
              <span className="font-semibold tabular-nums">{Math.round(correctionStrength * 100)}%</span>
            </div>
            <div className="grid grid-cols-3 gap-2">
              {PRESETS.map((preset) => {
                const active = Math.abs(correctionStrength - preset.value) < 0.01;
                return (
                  <button
                    key={preset.key}
                    type="button"
                    onClick={() => onChangeParams({ correctionStrength: preset.value })}
                    className="px-3 py-2 rounded-full text-xs font-medium transition-colors"
                    style={{
                      backgroundColor: active ? "var(--accent)" : "var(--surface-soft)",
                      color: active ? "var(--accent-ink)" : "var(--ink-primary)",
                      border: `1px solid ${active ? "var(--accent)" : "var(--border-hairline)"}`,
                    }}
                  >
                    {t[preset.key]}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="karaoke-reverb" style={{ color: "var(--ink-secondary)" }}>
                  {t.reverbAmountLabel}
                </label>
                <span className="font-semibold tabular-nums">{Math.round(reverbAmount * 100)}%</span>
              </div>
              <input
                id="karaoke-reverb"
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={reverbAmount}
                onChange={(e) => onChangeParams({ reverbAmount: Number(e.target.value) })}
                className="w-full"
              />
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="karaoke-gain" style={{ color: "var(--ink-secondary)" }}>
                  {t.vocalTrimLabel}
                </label>
                <span className="font-semibold tabular-nums">
                  {vocalGainDb > 0 ? `+${vocalGainDb.toFixed(1)}` : vocalGainDb.toFixed(1)} dB
                </span>
              </div>
              <input
                id="karaoke-gain"
                type="range"
                min={-6}
                max={6}
                step={0.5}
                value={vocalGainDb}
                onChange={(e) => onChangeParams({ vocalGainDb: Number(e.target.value) })}
                className="w-full"
              />
            </div>
          </div>
        </div>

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
            className="vs-btn-primary px-6 py-2.5 text-sm inline-flex items-center gap-2"
          >
            {submitting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
            {t.processStudioBtn}
          </button>
        </div>
      </section>
    </div>
  );
}

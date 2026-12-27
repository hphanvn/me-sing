import { useCallback, useEffect, useRef, useState } from "react";
import { encodeMonoWav16, resampleMonoLinear } from "../utils/audioSync";

const TARGET_SAMPLE_RATE = 48000;

export interface RecordingResult {
  wavBlob: Blob;
  samples: Float32Array;
  sampleRate: number;
  durationSec: number;
  objectUrl: string;
}

export interface UseWavRecorderState {
  isRecording: boolean;
  isSupported: boolean;
  durationSec: number;
  peakDbfs: number;
  rmsDbfs: number;
  isClipping: boolean;
  actualSampleRate: number | null;
  error: string | null;
  recording: RecordingResult | null;
  start: () => Promise<boolean>;
  stop: () => Promise<RecordingResult | null>;
  reset: () => void;
  loadUploadedFile: (file: File) => Promise<void>;
}

function linToDbfs(v: number): number {
  if (v <= 1e-6) return -60;
  return Math.max(-60, Math.min(0, 20 * Math.log10(v)));
}

function concatChunks(chunks: Float32Array[]): Float32Array {
  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Float32Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

export function useWavRecorder(): UseWavRecorderState {
  const [isRecording, setIsRecording] = useState(false);
  const [durationSec, setDurationSec] = useState(0);
  const [peakDbfs, setPeakDbfs] = useState(-60);
  const [rmsDbfs, setRmsDbfs] = useState(-60);
  const [isClipping, setIsClipping] = useState(false);
  const [actualSampleRate, setActualSampleRate] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [recording, setRecording] = useState<RecordingResult | null>(null);

  const ctxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const sourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const workletRef = useRef<AudioWorkletNode | null>(null);
  const sinkRef = useRef<GainNode | null>(null);
  const chunksRef = useRef<Float32Array[]>([]);
  const clipTimerRef = useRef<number | null>(null);
  const startTimeRef = useRef<number>(0);
  const durationTimerRef = useRef<number | null>(null);
  const objectUrlRef = useRef<string | null>(null);
  const sessionGenRef = useRef<number>(0);
  const flushResolverRef = useRef<(() => void) | null>(null);

  const isSupported =
    typeof navigator !== "undefined" &&
    Boolean(navigator.mediaDevices?.getUserMedia) &&
    typeof AudioContext !== "undefined";

  const teardownGraph = useCallback(() => {
    if (flushResolverRef.current) {
      const done = flushResolverRef.current;
      flushResolverRef.current = null;
      done();
    }
    if (durationTimerRef.current !== null) {
      window.clearInterval(durationTimerRef.current);
      durationTimerRef.current = null;
    }
    try {
      workletRef.current?.port.close();
      workletRef.current?.disconnect();
    } catch {
      // node already detached
    }
    sourceRef.current?.disconnect();
    sinkRef.current?.disconnect();
    streamRef.current?.getTracks().forEach((track) => track.stop());
    if (ctxRef.current) {
      void ctxRef.current.close();
    }
    ctxRef.current = null;
    streamRef.current = null;
    sourceRef.current = null;
    workletRef.current = null;
    sinkRef.current = null;
  }, []);

  const clearObjectUrl = useCallback(() => {
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      sessionGenRef.current += 1;
      teardownGraph();
      clearObjectUrl();
      if (clipTimerRef.current !== null) {
        window.clearTimeout(clipTimerRef.current);
      }
    };
  }, [clearObjectUrl, teardownGraph]);

  const start = useCallback(async (): Promise<boolean> => {
    setError(null);
    if (!isSupported) {
      setError(
        "Microphone capture requires HTTPS or localhost with AudioWorklet support. You can also upload a raw WAV take below."
      );
      return false;
    }
    sessionGenRef.current += 1;
    const myGen = sessionGenRef.current;

    teardownGraph();
    clearObjectUrl();
    setRecording(null);
    chunksRef.current = [];
    setDurationSec(0);
    setPeakDbfs(-60);
    setRmsDbfs(-60);
    setIsClipping(false);

    let stream: MediaStream | null = null;
    let ctx: AudioContext | null = null;
    try {
      // Explicitly disable ALL browser voice-processing filters for clean studio DSP input.
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          sampleRate: TARGET_SAMPLE_RATE,
          channelCount: 1,
        },
      });
      if (sessionGenRef.current !== myGen) {
        stream.getTracks().forEach((track) => track.stop());
        return false;
      }

      ctx = new AudioContext({ sampleRate: TARGET_SAMPLE_RATE });
      await ctx.audioWorklet.addModule("/wav-recorder-worklet.js");
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      if (sessionGenRef.current !== myGen) {
        stream.getTracks().forEach((track) => track.stop());
        void ctx.close();
        return false;
      }

      const source = ctx.createMediaStreamSource(stream);
      const worklet = new AudioWorkletNode(ctx, "wav-recorder-processor", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        channelCount: 1,
      });
      const silentSink = ctx.createGain();
      silentSink.gain.value = 0;

      worklet.port.onmessage = (
        evt: MessageEvent<{ type: string; samples?: Float32Array; peak?: number; rms?: number }>
      ) => {
        const msg = evt.data;
        if (!msg) return;
        if (msg.type === "flushed") {
          const done = flushResolverRef.current;
          flushResolverRef.current = null;
          done?.();
          return;
        }
        if (msg.type !== "chunk" || !msg.samples) return;
        chunksRef.current.push(msg.samples);
        const pDb = linToDbfs(msg.peak ?? 0);
        const rDb = linToDbfs(msg.rms ?? 0);
        setPeakDbfs(pDb);
        setRmsDbfs(rDb);
        if (pDb > -1.0) {
          setIsClipping(true);
          if (clipTimerRef.current !== null) window.clearTimeout(clipTimerRef.current);
          clipTimerRef.current = window.setTimeout(() => setIsClipping(false), 1200);
        }
      };

      source.connect(worklet);
      worklet.connect(silentSink);
      silentSink.connect(ctx.destination);

      ctxRef.current = ctx;
      streamRef.current = stream;
      sourceRef.current = source;
      workletRef.current = worklet;
      sinkRef.current = silentSink;
      setActualSampleRate(ctx.sampleRate);
      setIsRecording(true);
      startTimeRef.current = performance.now();
      durationTimerRef.current = window.setInterval(() => {
        setDurationSec((performance.now() - startTimeRef.current) / 1000);
      }, 100);
      return true;
    } catch (err) {
      stream?.getTracks().forEach((track) => track.stop());
      if (ctx) void ctx.close();
      if (sessionGenRef.current === myGen) {
        teardownGraph();
        const message =
          err instanceof Error
            ? err.message
            : "Could not access microphone. Check browser permissions and wear headphones.";
        setError(message);
      }
      return false;
    }
  }, [clearObjectUrl, isSupported, teardownGraph]);

  const stop = useCallback(async (): Promise<RecordingResult | null> => {
    sessionGenRef.current += 1;
    const myGen = sessionGenRef.current;
    const captureSr = ctxRef.current?.sampleRate ?? TARGET_SAMPLE_RATE;
    const worklet = workletRef.current;

    // Ask the AudioWorklet to flush its trailing partial buffer before teardown (<= 2047 samples).
    if (worklet) {
      await new Promise<void>((resolve) => {
        let settled = false;
        const finish = () => {
          if (settled) return;
          settled = true;
          window.clearTimeout(timer);
          if (flushResolverRef.current === finish) flushResolverRef.current = null;
          resolve();
        };
        const timer = window.setTimeout(finish, 120);
        flushResolverRef.current = finish;
        try {
          worklet.port.postMessage({ type: "flush" });
        } catch {
          finish();
        }
      });
    }
    if (sessionGenRef.current !== myGen) {
      return null;
    }

    teardownGraph();
    setIsRecording(false);
    setPeakDbfs(-60);
    setRmsDbfs(-60);

    const raw = concatChunks(chunksRef.current);
    chunksRef.current = [];
    if (raw.length === 0) {
      setError("No microphone audio was captured. Try recording again.");
      return null;
    }
    const mono48k = resampleMonoLinear(raw, captureSr, TARGET_SAMPLE_RATE);
    const wavBlob = encodeMonoWav16(mono48k, TARGET_SAMPLE_RATE);
    const url = URL.createObjectURL(wavBlob);
    objectUrlRef.current = url;
    const dur = mono48k.length / TARGET_SAMPLE_RATE;
    const result: RecordingResult = {
      wavBlob,
      samples: mono48k,
      sampleRate: TARGET_SAMPLE_RATE,
      durationSec: dur,
      objectUrl: url,
    };
    setDurationSec(dur);
    setActualSampleRate(TARGET_SAMPLE_RATE);
    setRecording(result);
    return result;
  }, [teardownGraph]);

  const reset = useCallback(() => {
    sessionGenRef.current += 1;
    teardownGraph();
    clearObjectUrl();
    chunksRef.current = [];
    setIsRecording(false);
    setRecording(null);
    setDurationSec(0);
    setPeakDbfs(-60);
    setRmsDbfs(-60);
    setIsClipping(false);
    setError(null);
  }, [clearObjectUrl, teardownGraph]);

  const loadUploadedFile = useCallback(
    async (file: File) => {
      setError(null);
      reset();
      const myGen = sessionGenRef.current;
      const decodeCtx = new AudioContext({ sampleRate: TARGET_SAMPLE_RATE });
      try {
        const arr = await file.arrayBuffer();
        if (sessionGenRef.current !== myGen) return;
        const decoded = await decodeCtx.decodeAudioData(arr.slice(0));
        if (sessionGenRef.current !== myGen) return;

        const len = decoded.length;
        const mono = new Float32Array(len);
        const channels = decoded.numberOfChannels;
        for (let ch = 0; ch < channels; ch += 1) {
          const data = decoded.getChannelData(ch);
          for (let i = 0; i < len; i += 1) {
            mono[i] += data[i] / channels;
          }
        }
        const mono48k = resampleMonoLinear(mono, decoded.sampleRate, TARGET_SAMPLE_RATE);
        const wavBlob = encodeMonoWav16(mono48k, TARGET_SAMPLE_RATE);
        const url = URL.createObjectURL(wavBlob);
        clearObjectUrl();
        objectUrlRef.current = url;
        const dur = mono48k.length / TARGET_SAMPLE_RATE;
        setDurationSec(dur);
        setActualSampleRate(TARGET_SAMPLE_RATE);
        setRecording({
          wavBlob,
          samples: mono48k,
          sampleRate: TARGET_SAMPLE_RATE,
          durationSec: dur,
          objectUrl: url,
        });
      } catch (err) {
        if (sessionGenRef.current === myGen) {
          setError(err instanceof Error ? err.message : "Could not decode uploaded vocal audio.");
        }
      } finally {
        void decodeCtx.close().catch(() => {});
      }
    },
    [clearObjectUrl, reset]
  );

  return {
    isRecording,
    isSupported,
    durationSec,
    peakDbfs,
    rmsDbfs,
    isClipping,
    actualSampleRate,
    error,
    recording,
    start,
    stop,
    reset,
    loadUploadedFile,
  };
}

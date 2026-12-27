/** Utilities for 48 kHz mono WAV encoding, resampling, loop windowing, and beep calibration. */

export function resampleMonoLinear(
  samples: Float32Array,
  fromSr: number,
  toSr: number
): Float32Array {
  if (fromSr === toSr || samples.length === 0) {
    return samples;
  }
  const ratio = fromSr / toSr;
  const outLen = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i += 1) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = samples[Math.min(idx, samples.length - 1)];
    const s1 = samples[Math.min(idx + 1, samples.length - 1)];
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

export function encodeMonoWav16(samples: Float32Array, sampleRate = 48000): Blob {
  const numSamples = samples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeAscii = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i += 1) {
      view.setUint8(offset + i, text.charCodeAt(i));
    }
  };

  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // 16-bit signed PCM
  writeAscii(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i += 1) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

export function findLoudestWindowStartSec(
  samples: Float32Array,
  sampleRate: number,
  windowSec = 10
): number {
  const totalSec = samples.length / Math.max(1, sampleRate);
  if (totalSec <= windowSec) return 0;

  const winSamples = Math.floor(windowSec * sampleRate);
  const hopSamples = Math.max(1, Math.floor(0.25 * sampleRate));
  let bestStart = 0;
  let bestEnergy = -1;

  for (let start = 0; start <= samples.length - winSamples; start += hopSamples) {
    let sum = 0;
    const step = 16;
    for (let i = start; i < start + winSamples; i += step) {
      const v = samples[i];
      sum += v * v;
    }
    if (sum > bestEnergy) {
      bestEnergy = sum;
      bestStart = start;
    }
  }
  return Math.max(0, Math.round((bestStart / sampleRate) * 10) / 10);
}

/**
 * Estimate round-trip acoustic latency (ms) by locating peaks near expected beep timestamps.
 * Returns offset rounded to 5 ms steps clamped to [-250, +250] ms, or null if unclear.
 */
export function detectBeepCalibrationOffsetMs(
  recorded: Float32Array,
  sampleRate: number,
  expectedBeepTimesSec: number[]
): number | null {
  if (recorded.length === 0 || expectedBeepTimesSec.length === 0) {
    return null;
  }
  const offsetsMs: number[] = [];
  const winHalf = Math.floor(0.3 * sampleRate);
  const envStep = Math.max(1, Math.floor(0.002 * sampleRate));

  for (const tSec of expectedBeepTimesSec) {
    const center = Math.floor(tSec * sampleRate);
    const start = Math.max(0, center - Math.floor(0.1 * sampleRate));
    const end = Math.min(recorded.length, center + winHalf);
    if (end - start < envStep * 4) continue;

    let maxEnv = 0;
    let peakIdx = -1;
    let noiseSum = 0;
    let count = 0;

    for (let pos = start; pos < end - envStep; pos += envStep) {
      let sq = 0;
      for (let i = 0; i < envStep; i += 1) {
        const s = recorded[pos + i];
        sq += s * s;
      }
      const rms = Math.sqrt(sq / envStep);
      noiseSum += rms;
      count += 1;
      if (rms > maxEnv) {
        maxEnv = rms;
        peakIdx = pos;
      }
    }

    const avgEnv = count > 0 ? noiseSum / count : 0;
    if (peakIdx >= 0 && maxEnv > Math.max(0.015, avgEnv * 3.0)) {
      const detectedSec = peakIdx / sampleRate;
      const offsetMs = (tSec - detectedSec) * 1000;
      offsetsMs.push(offsetMs);
    }
  }

  if (offsetsMs.length === 0) return null;
  offsetsMs.sort((a, b) => a - b);
  const median = offsetsMs[Math.floor(offsetsMs.length / 2)];
  const rounded = Math.round(median / 5) * 5;
  return Math.max(-250, Math.min(250, rounded));
}

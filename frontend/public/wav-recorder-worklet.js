/* AudioWorkletProcessor capturing uncompressed mono Float32 PCM chunks and live levels. */

class WavRecorderProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._bufferSize = 2048;
    this._buffer = new Float32Array(this._bufferSize);
    this._writeIndex = 0;
    this.port.onmessage = (evt) => {
      if (evt.data && evt.data.type === "flush") {
        this._flush();
        this.port.postMessage({ type: "flushed" });
      }
    };
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) {
      return true;
    }
    const channel = input[0];
    let offset = 0;

    while (offset < channel.length) {
      const remaining = this._bufferSize - this._writeIndex;
      const toCopy = Math.min(remaining, channel.length - offset);
      this._buffer.set(channel.subarray(offset, offset + toCopy), this._writeIndex);
      this._writeIndex += toCopy;
      offset += toCopy;

      if (this._writeIndex >= this._bufferSize) {
        this._flush();
      }
    }
    return true;
  }

  _flush() {
    if (this._writeIndex <= 0) return;
    const chunk = this._buffer.slice(0, this._writeIndex);
    let peak = 0;
    let sumSq = 0;
    for (let i = 0; i < chunk.length; i += 1) {
      const v = chunk[i];
      const av = v < 0 ? -v : v;
      if (av > peak) peak = av;
      sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / Math.max(1, chunk.length));
    this.port.postMessage({ type: "chunk", samples: chunk, peak, rms }, [chunk.buffer]);
    this._writeIndex = 0;
  }
}

registerProcessor("wav-recorder-processor", WavRecorderProcessor);

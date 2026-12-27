// AudioWorkletProcessor that downmixes tab audio to mono Float32 frames (~100ms chunks)
// and posts them to the main thread for WebSocket transmission.

class TingBiaoPcmProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._chunkSamples = Math.max(1024, Math.round(sampleRate * 0.1));
    this._buffer = new Float32Array(this._chunkSamples);
    this._offset = 0;
    this._stopped = false;
    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (msg && (msg.type === "flush" || msg.type === "stop")) {
        if (this._offset > 0) {
          const tail = this._buffer.slice(0, this._offset);
          this.port.postMessage(tail.buffer, [tail.buffer]);
          this._offset = 0;
        }
        if (msg.type === "stop") {
          this._stopped = true;
        }
      }
    };
  }

  process(inputs) {
    if (this._stopped) {
      return false;
    }
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }
    const ch0 = input[0];
    if (!ch0 || ch0.length === 0) {
      return true;
    }
    const ch1 = input.length > 1 ? input[1] : null;
    const frames = ch0.length;

    for (let i = 0; i < frames; i++) {
      const sample = ch1 ? (ch0[i] + ch1[i]) * 0.5 : ch0[i];
      this._buffer[this._offset++] = sample;
      if (this._offset >= this._chunkSamples) {
        const copy = this._buffer.slice(0);
        this.port.postMessage(copy.buffer, [copy.buffer]);
        this._offset = 0;
      }
    }
    return true;
  }
}

registerProcessor("tingbiao-pcm-processor", TingBiaoPcmProcessor);

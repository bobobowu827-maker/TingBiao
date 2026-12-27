// AudioWorkletProcessor that collects mono Float32 samples and emits Int16 PCM chunks (~100ms @ 16kHz).
class TingBiaoPcmProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.chunkSamples =
      (options && options.processorOptions && options.processorOptions.chunkSamples) || 1600;
    this.buffer = new Int16Array(this.chunkSamples);
    this.offset = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }
    const ch0 = input[0];
    const ch1 = input.length > 1 ? input[1] : null;
    if (!ch0) {
      return true;
    }

    for (let i = 0; i < ch0.length; i++) {
      let sample = ch1 ? 0.5 * (ch0[i] + ch1[i]) : ch0[i];
      if (sample > 1.0) sample = 1.0;
      else if (sample < -1.0) sample = -1.0;
      this.buffer[this.offset++] =
        sample < 0 ? Math.round(sample * 32768) : Math.round(sample * 32767);

      if (this.offset >= this.chunkSamples) {
        const out = this.buffer;
        this.buffer = new Int16Array(this.chunkSamples);
        this.offset = 0;
        this.port.postMessage(out.buffer, [out.buffer]);
      }
    }
    return true;
  }
}

registerProcessor("tingbiao-pcm-processor", TingBiaoPcmProcessor);

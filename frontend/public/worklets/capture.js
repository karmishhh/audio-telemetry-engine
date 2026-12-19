// Collects mono input into fixed-size chunks (e.g. 20 ms) and transfers them to the main
// thread without copying. Runs on the audio rendering thread.
class AteCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.chunk = options.processorOptions.chunkSamples;
    this.buf = new Float32Array(this.chunk);
    this.n = 0;
    this.active = true;
    this.port.onmessage = (e) => {
      if (e.data === "stop") this.active = false;
    };
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) {
      for (let i = 0; i < ch.length; i++) {
        this.buf[this.n++] = ch[i];
        if (this.n === this.chunk) {
          this.port.postMessage(this.buf, [this.buf.buffer]);
          this.buf = new Float32Array(this.chunk);
          this.n = 0;
        }
      }
    }
    return this.active;
  }
}
registerProcessor("ate-capture", AteCapture);

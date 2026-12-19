// Jitter-buffered playout of the enhanced stream returned by the server.
// A small pre-buffer (default 30 ms) absorbs network jitter; underruns re-arm it.
// Latency ceiling: if a burst (main-thread stall, network hiccup) leaves more than
// maxMs queued, skip back to the target instead of carrying that delay forever.
class AtePlayer extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options.processorOptions || {};
    const prebufferMs = opts.prebufferMs || 30;
    this.maxBuffered = Math.round((sampleRate * (opts.maxMs || 100)) / 1000);
    this.skips = 0;
    this.cap = Math.round(sampleRate * 4);
    this.ring = new Float32Array(this.cap);
    this.r = 0;
    this.w = 0;
    this.size = 0;
    this.underruns = 0;
    this.started = false;
    this.prebuffer = Math.round((sampleRate * prebufferMs) / 1000);
    this.frames = 0;
    this.port.onmessage = (e) => {
      const d = e.data;
      if (d === "flush") {
        this.r = this.w = this.size = 0;
        this.started = false;
        return;
      }
      for (let i = 0; i < d.length; i++) {
        if (this.size === this.cap) {
          this.r = (this.r + 1) % this.cap; // overflow: drop oldest
          this.size--;
        }
        this.ring[this.w] = d[i];
        this.w = (this.w + 1) % this.cap;
        this.size++;
      }
      if (this.size > this.maxBuffered) {
        const drop = this.size - this.prebuffer;
        this.r = (this.r + drop) % this.cap;
        this.size -= drop;
        this.skips++;
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    if (!this.started && this.size >= this.prebuffer) this.started = true;
    for (let i = 0; i < out.length; i++) {
      if (this.started && this.size > 0) {
        out[i] = this.ring[this.r];
        this.r = (this.r + 1) % this.cap;
        this.size--;
      } else {
        out[i] = 0;
        if (this.started) {
          this.underruns++;
          this.started = false;
        }
      }
    }
    for (let c = 1; c < outputs[0].length; c++) outputs[0][c].set(out);
    this.frames += out.length;
    if (this.frames >= sampleRate / 4) {
      this.frames = 0;
      this.port.postMessage({
        bufferedMs: (this.size / sampleRate) * 1000,
        underruns: this.underruns,
        skips: this.skips,
      });
    }
    return true;
  }
}
registerProcessor("ate-player", AtePlayer);

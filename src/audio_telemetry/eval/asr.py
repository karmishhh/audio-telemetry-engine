from __future__ import annotations

import re
import sys

import numpy as np

from audio_telemetry.core.audio import AudioSignal

_DEGENERATE = re.compile(r"^([^\w\s])\1{9,}$")


class WhisperASR:
    """faster-whisper (CTranslate2), greedy decoding, no VAD/conditioning — deterministic
    and isolates the *acoustic* effect of pre-processing.

    ``device``: "cpu" (int8), "mps" (Apple GPU, float16) or "cuda" (int8_float32 suits
    Pascal cards such as the GTX 1060, which lack fast FP16).
    """

    DEFAULT_COMPUTE = {"cpu": "int8", "mps": "float16", "cuda": "int8_float32"}

    def __init__(
        self,
        model: str = "base.en",
        threads: int = 4,
        device: str = "cpu",
        compute_type: str | None = None,
    ) -> None:
        self.name = f"whisper-{model}"
        self._args = (model, device, compute_type or self.DEFAULT_COMPUTE.get(device, "default"))
        self._threads = threads
        self.reloads = 0
        self._load()

    def _load(self) -> None:
        from faster_whisper import WhisperModel

        model, device, compute = self._args
        self._m = None  # free the old (possibly wedged) model before loading a new one
        self._m = WhisperModel(model, device=device, compute_type=compute,
                               cpu_threads=self._threads)  # fmt: skip

    def transcribe(self, signal: AudioSignal, retries: int = 2) -> str:
        x = signal.standardize(16_000).samples.astype(np.float32)
        for _ in range(retries + 1):
            text = self._decode(x)
            if not _DEGENERATE.match(text):
                return text
            # e.g. "!!!!!!…": CTranslate2's experimental Metal backend occasionally wedges
            # after hours of decoding. A broken backend, not a recognition error: reload.
            self.reloads += 1
            print(f"  [{self.name}] degenerate output — reloading model ({self.reloads})",
                  file=sys.stderr, flush=True)  # fmt: skip
            self._load()
        raise RuntimeError(f"{self.name}: degenerate output {text[:20]!r}… (backend fault)")

    def _decode(self, x: np.ndarray) -> str:
        segments, _ = self._m.transcribe(
            x,
            language="en",
            beam_size=1,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=False,
            without_timestamps=True,
        )
        return " ".join(s.text.strip() for s in segments).strip()

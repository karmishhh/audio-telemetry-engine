import pytest

from audio_telemetry.core.pipeline import Pipeline, PipelineConfigError, PipelineContext, Stage
from audio_telemetry.processors.codec import DecodeStage
from audio_telemetry.processors.diagnostics import DiagnosticsStage


class _FakeEnhancer(Stage):
    requires = ("signal",)
    provides = ("signal",)
    exclusive_group = "enhancer"

    def __init__(self, name: str, **kw):
        super().__init__(**kw)
        self.name = name

    def process(self, ctx: PipelineContext) -> None:
        ctx["signal"] = ctx["signal"]


def test_decode_and_diagnose(encoded_inputs):
    pipe = Pipeline(
        [DecodeStage(), DiagnosticsStage("pre"), _FakeEnhancer("noop"), DiagnosticsStage("post")]
    )
    ctx = pipe.run(raw_bytes=encoded_inputs["raw_ulaw"], filename="x.ulaw")
    assert ctx["codec_info"].badge.startswith("G.711 μ-law")
    assert ctx["quality_pre"].sample_rate == 16_000
    assert ctx["quality_delta"].snr_db == pytest.approx(0.0, abs=1e-6)
    tel = ctx["telemetry"]
    assert [t.stage for t in tel.stages] == [
        "decode",
        "diagnostics_pre",
        "noop",
        "diagnostics_post",
    ]
    assert tel.rtf is not None and tel.rtf < 1.0


def test_enhancers_cannot_be_stacked():
    with pytest.raises(PipelineConfigError, match="exclusive"):
        Pipeline([DecodeStage(), _FakeEnhancer("rnnoise"), _FakeEnhancer("dfn3")])


def test_disabled_stage_does_not_conflict_and_is_reported(encoded_inputs):
    pipe = Pipeline([DecodeStage(), _FakeEnhancer("rnnoise"), _FakeEnhancer("dfn3", enabled=False)])
    ctx = pipe.run(raw_bytes=encoded_inputs["wav_pcm16"])
    assert ctx["telemetry"].stages[-1].skipped


def test_missing_dependency_detected():
    with pytest.raises(PipelineConfigError, match="requires"):
        Pipeline([DiagnosticsStage("pre")])


class _SlowLoad(Stage):
    name = "slow_load"
    requires = ("signal",)

    def __init__(self):
        super().__init__()
        self.loaded = False

    def prepare(self) -> None:
        if not self.loaded:
            import time

            time.sleep(0.2)  # simulated model load
            self.loaded = True

    def process(self, ctx: PipelineContext) -> None:
        pass


def test_model_loading_is_reported_separately(encoded_inputs):
    pipe = Pipeline([DecodeStage(), _SlowLoad()])
    cold = pipe.run(raw_bytes=encoded_inputs["wav_pcm16"])["telemetry"]
    slow = cold.stages[-1]
    assert slow.setup_ms >= 190 and slow.ms < 50  # load time kept out of latency
    assert cold.setup_ms >= 190 and cold.total_ms < 190
    warm = pipe.run(raw_bytes=encoded_inputs["wav_pcm16"])["telemetry"]
    assert warm.setup_ms < 5  # second request on a warm pipeline pays nothing

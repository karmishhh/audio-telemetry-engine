import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.processors.diarization import (
    SherpaOnnxDiarizer,
    _relabel,
    frame_labels,
    merge_clusters,
    run_diarization,
    turn_pieces,
)
from audio_telemetry.processors.vad import run_vad
from audio_telemetry.schemas import SpeakerTurn

pytestmark = pytest.mark.models


def _require_sherpa():
    ok, why = SherpaOnnxDiarizer.availability()
    if not ok:
        pytest.skip(why)


def frame_accuracy(ref: list[SpeakerTurn], hyp: list[SpeakerTurn], dur: float) -> float:
    """Speaker accuracy over reference speech frames under the best label mapping."""
    r, h = frame_labels(ref, dur), frame_labels(hyp, dur)
    n = min(r.size, h.size)
    r, h = r[:n], h[:n]
    nr, nh = int(r.max()) + 1, int(max(h.max(), 0)) + 1
    conf = np.zeros((nr, nh))
    for i in range(nr):
        for j in range(nh):
            conf[i, j] = np.sum((r == i) & (h == j))
    rows, cols = linear_sum_assignment(-conf)
    return float(conf[rows, cols].sum() / max((r >= 0).sum(), 1))


def test_relabel_orders_by_first_appearance():
    turns = _relabel([(5.0, 6.0, 7), (0.0, 1.0, 3), (2.0, 3.0, 7)])
    assert [t.speaker for t in turns] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_01"]


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_merge_clusters_joins_split_voices_only():
    a, a2, b = _unit([1, 0.1, 0]), _unit([1, -0.1, 0]), _unit([0, 1, 0])
    pieces = [("A", 10, a), ("A2", 10, a2), ("B", 10, b)]
    m = merge_clusters(pieces, similarity=0.75, min_share=0.0)
    assert m["A"] == m["A2"] != m["B"]


def test_merge_clusters_folds_tiny_clusters_into_nearest():
    a, b, odd = _unit([1, 0, 0]), _unit([0, 1, 0]), _unit([0.3, 0, 1])  # odd ≈ nobody
    pieces = [("A", 50, a), ("B", 50, b), ("X", 1, odd)]
    assert len(set(merge_clusters(pieces, 0.75, 0.0).values())) == 3
    m = merge_clusters(pieces, 0.75, 0.02)
    assert m["X"] == m["A"] != m["B"]


def test_turn_pieces_split_long_turns_and_drop_scraps():
    got = list(turn_pieces([(0.0, 13.2, "A"), (20.0, 20.3, "B"), (30.0, 36.4, "C")]))
    assert got == [("A", 0.0, 6.0), ("A", 6.0, 12.0), ("A", 12.0, 13.2), ("C", 30.0, 36.4)]


def test_four_voice_conversation(tts_conversation):
    """The estimated-count defaults (threshold 0.9 + merge pass) trade a little separation
    of near-identical voices for far less over-splitting of real ones (AMI DER 69 → 26 %).
    The two macOS female voices are such a pair: one speaker at the defaults, two at the old
    0.6 threshold."""
    _require_sherpa()
    sig, truth = tts_conversation
    ref = [SpeakerTurn(start_s=s, end_s=e, speaker=v) for s, e, v in truth]
    vad = run_vad(sig)
    result = run_diarization(sig, "sherpa-onnx", None, vad.segments)
    assert result.backend == "sherpa-onnx" and result.num_speakers == 3
    merged = [SpeakerTurn(start_s=t.start_s, end_s=t.end_s, speaker=t.speaker.rstrip("2"))
              if t.speaker.startswith("female") else t for t in ref]  # fmt: skip
    assert frame_accuracy(merged, result.turns, sig.duration_s) > 0.9

    strict = SherpaOnnxDiarizer().diarize(sig, None, threshold=0.6)
    assert strict.num_speakers == 4
    assert frame_accuracy(ref, strict.turns, sig.duration_s) > 0.9


def test_known_speaker_count(tts_conversation):
    _require_sherpa()
    sig, truth = tts_conversation
    two = AudioSignal(sig.samples[: int(truth[1][1] * 16_000)], 16_000)  # male2 + female2
    assert run_diarization(two, "sherpa-onnx", num_speakers=2).num_speakers == 2


def test_missing_backend_degrades_gracefully(speech_real):
    result = run_diarization(speech_real, "nemo-sortformer")
    if result.backend == "nemo-sortformer":
        pytest.skip("NeMo is installed here")
    assert result.backend == "single" and result.num_speakers == 1
    assert any("fell back" in n for n in result.notes)


def test_pick_source_prefers_raw_audio(speech_real):
    from audio_telemetry.processors.diarization import pick_source

    raw = AudioSignal(speech_real.samples * 0.5, speech_real.sample_rate)
    assert pick_source(speech_real, raw) == (raw, True)
    assert pick_source(speech_real, None) == (speech_real, False)  # nothing was enhanced


def test_live_recording_diarizes_raw_audio(speech_real):
    from audio_telemetry.api.workers import analyze_recording
    from audio_telemetry.processors.diarization import RAW_AUDIO_NOTE

    x, sr = speech_real.samples, speech_real.sample_rate
    seg = [{"start_s": 0.0, "end_s": speech_real.duration_s}]
    for count in (2, None):
        with_raw = analyze_recording(x, sr, seg, True, count, False, raw=(x * 0.5, sr))
        assert RAW_AUDIO_NOTE in with_raw["diarization"]["notes"]
    plain = analyze_recording(x, sr, seg, True, None, False)  # not enhanced
    assert RAW_AUDIO_NOTE not in plain["diarization"]["notes"]


def test_turns_are_not_trimmed_to_vad(tts_conversation):
    _require_sherpa()
    from audio_telemetry.schemas import SpeechSegment

    sig, _ = tts_conversation
    tiny = [SpeechSegment(start_s=0.0, end_s=1.0)]  # a VAD that heard almost nothing
    assert (
        run_diarization(sig, "sherpa-onnx", 4, tiny).turns
        == run_diarization(sig, "sherpa-onnx", 4).turns
    )

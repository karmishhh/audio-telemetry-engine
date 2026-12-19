from itertools import permutations

import numpy as np
import pytest
import soundfile as sf

from audio_telemetry.eval import segmentation as seg
from audio_telemetry.schemas import SpeakerTurn


def _turns(*items):
    return [SpeakerTurn(start_s=s, end_s=e, speaker=k) for s, e, k in items]


def test_der_counts_each_error_type():
    ref = np.zeros((2, 1000), bool)
    ref[0, :400] = True
    ref[1, 500:900] = True
    every = np.ones(1000, bool)
    perfect = _turns((0, 4, "x"), (5, 9, "y"))
    assert seg.der_counts(perfect, ref, every).tolist() == [0, 0, 0, 800]
    one = _turns((0, 4, "x"), (5, 9, "x"))
    assert seg.der_counts(one, ref, every).tolist() == [0, 0, 400, 800]
    off = _turns((1, 4, "y"), (5, 10, "x"))
    assert seg.der_counts(off, ref, every).tolist() == [100, 100, 0, 800]
    assert seg.der_counts([], ref, every).tolist() == [800, 0, 0, 800]


@pytest.mark.parametrize("seed", range(8))
def test_der_matches_brute_force_mapping(seed):
    rng = np.random.default_rng(seed)
    ref = rng.random((3, 100)) < 0.3  # overlapping speakers on both sides
    hyp = rng.random((4, 100)) < 0.3
    turns = _turns(*[(s / 100, e / 100, f"h{j}") for j in range(4) for s, e in seg.runs(hyp[j])])
    miss, fa, conf, total = seg.der_counts(turns, ref, np.ones(100, bool))
    best = max(
        sum((ref[i] & hyp[j]).sum() for i, j in enumerate(p)) for p in permutations(range(4), 3)
    )
    nr, nh = ref.sum(0), hyp.sum(0)
    assert miss + fa + conf == np.maximum(nr, nh).sum() - best
    assert total == nr.sum()


def test_reference_marks_speech_pauses_and_gaps(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.0002, 4 * seg.SR)
    for a, b in ((0.5, 1.5), (1.65, 2.5), (3.1, 3.8)):  # 150 ms and 600 ms pauses
        x[int(a * seg.SR) : int(b * seg.SR)] += rng.normal(0, 0.1, round((b - a) * seg.SR))
    path = tmp_path / "u.wav"
    sf.write(path, x, seg.SR)
    s = seg.Session("t", (seg.Turn("a", str(path), 1.0, 1.0),), tail_s=1.0)

    speech, scored, gap = s.vad_reference()
    assert s.n_frames == 600
    assert gap[:100].all() and gap[500:].all() and not gap[100:500].any()
    assert speech[200] and scored[200]
    assert not scored[257]  # short pause: no right answer
    assert not speech[380] and scored[380]  # long pause: non-speech
    assert not scored[151]  # boundary collar
    ref, _ = s.diar_reference()
    assert ref[0, 257] and not ref[0, 380]


def test_auc_and_vad_counts():
    y = np.array([False, False, True, True])
    assert seg.auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert seg.auc(np.ones(4), y) == 0.5
    hyp = np.array([True, False, False, True])
    assert seg.vad_counts(hyp, y, np.ones(4, bool)).tolist() == [1, 2, 1, 2]


def test_clip_to_speech_reproduces_old_trimming():
    from audio_telemetry.schemas import SpeechSegment

    segs = [SpeechSegment(start_s=0.0, end_s=1.0), SpeechSegment(start_s=2.0, end_s=3.0)]
    out = seg.clip_to_speech(_turns((0.5, 2.05, "a"), (2.5, 4.0, "b")), segs)
    assert [(t.start_s, t.end_s, t.speaker) for t in out] == [(0.5, 1.0, "a"), (2.5, 3.0, "b")]
    keep = _turns((5, 6, "a"))
    assert seg.clip_to_speech(keep, segs) == keep  # nothing left: turns kept as they were

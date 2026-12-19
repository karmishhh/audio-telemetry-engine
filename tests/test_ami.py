import sys
from pathlib import Path

import numpy as np

from audio_telemetry.eval import ami

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _meeting(tmp_path: Path) -> ami.Meeting:
    (tmp_path / "rttm").mkdir()
    (tmp_path / "uem").mkdir()
    (tmp_path / "rttm" / "X1.rttm").write_text(
        "SPEAKER X1 1 0.50 1.00 <NA> <NA> B <NA> <NA>\n"
        "SPEAKER X1 1 1.20 1.00 <NA> <NA> A <NA> <NA>\n"  # overlaps B for 0.3 s
        "SPEAKER X1 1 2.40 0.50 <NA> <NA> A <NA> <NA>\n"  # 0.2 s pause after A's first turn
    )
    (tmp_path / "uem" / "X1.uem").write_text("X1 1 0.000 4.000\n")
    (m,) = ami.meetings(tmp_path)
    return m


def test_rttm_reference_keeps_overlap(tmp_path):
    m = _meeting(tmp_path)
    assert m.speakers == ["A", "B"] and m.uem == (0.0, 4.0)
    n = m.n_frames(10.0)
    assert n == 400  # clipped to the UEM
    ref = m.reference(n)
    assert ref[1, 50:150].all() and not ref[1, 150:].any()
    assert (ref.sum(0) == 2).sum() == 30


def test_vad_reference_unscores_short_pauses_and_collars(tmp_path):
    m = _meeting(tmp_path)
    speech, scored = m.vad_reference(400)
    assert speech[100] and scored[100]
    assert not speech[230] and not scored[230]  # 0.2 s pause: no right answer
    assert not speech[350] and scored[350]
    assert not scored[50]  # boundary collar
    assert m.diar_scored(400, 0.0).all()
    assert not m.diar_scored(400, 0.25)[50]


def test_chunked_enhancement_is_seamless(monkeypatch):
    import ami_benchmark as b

    from audio_telemetry.core.audio import AudioSignal

    def fake(name, signal, mix):  # identity "enhancer" at 48 kHz, as RNNoise/DFN3 run
        return signal.standardize(48_000), None

    monkeypatch.setattr("audio_telemetry.processors.enhancer.run_enhancer", fake)
    monkeypatch.setattr(b, "CHUNK_S", 1.0)
    monkeypatch.setattr(b, "OVERLAP_S", 0.25)
    t = np.arange(int(3.6 * ami.SR)) / ami.SR
    x = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    y = b.enhance_long("fake", x, 1.0)
    assert y.shape == x.shape
    ref = AudioSignal(x, ami.SR).standardize(48_000).standardize(ami.SR).samples
    assert np.max(np.abs(y[100:-100] - ref[100:-100])) < 1e-3

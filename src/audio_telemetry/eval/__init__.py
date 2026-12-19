"""ASR-in-the-loop evaluation: does pre-processing actually help speech recognition?

* :mod:`corpus`  — deterministic LibriSpeech test-clean subset + references
* :mod:`mixing`  — real-noise mixing at a target SNR, G.711 telephony channel
* :mod:`asr`     — Whisper (faster-whisper / CTranslate2, int8 CPU) wrapper
* :mod:`wer`     — Whisper-normalised WER with S/D/I counts and bootstrap CIs

Requires the ``eval`` extra (``pip install -e '.[eval]'``) and ``scripts/fetch_eval_data.py``.
"""

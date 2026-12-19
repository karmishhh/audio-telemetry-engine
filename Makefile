.PHONY: setup setup-dfn test testdata bench lint models samples serve docker ui ui-dev
setup:   ; uv venv --allow-existing --python 3.11 && uv pip install -e ".[api,dev,rnnoise,diar-onnx]"
setup-dfn: ; uv pip install -e ".[dfn]" && .venv/bin/python scripts/export_dfn3_onnx.py
testdata: ; .venv/bin/python scripts/fetch_test_audio.py
bench:   ; .venv/bin/python scripts/benchmark.py
models:  ; .venv/bin/python scripts/download_models.py
samples: ; .venv/bin/python scripts/generate_samples.py
test:    ; .venv/bin/pytest
lint:    ; .venv/bin/ruff check src tests scripts && .venv/bin/ruff format --check src tests scripts
serve:   ; .venv/bin/uvicorn audio_telemetry.api.app:app --reload
docker:  ; docker compose up --build
ui:      ; cd frontend && npm ci && npm run build      # then `make serve` serves it at :8000
ui-dev:  ; cd frontend && npm run dev                   # hot-reload UI on :5173, proxied to :8000

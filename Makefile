PY ?= .venv/bin/python

.PHONY: install dev test lint eval eval-fake run icons
install:
	uv venv .venv && uv pip install -p $(PY) -e ".[dev]"
run:
	$(PY) -m uvicorn app.main:app --app-dir backend --port 8001 --reload
test:
	$(PY) -m pytest -q && node --test extension/tests/*.test.js
lint:
	$(PY) -m ruff check backend eval training
eval:
	$(PY) -m eval.run_eval
eval-fake:
	EMBEDDING_BACKEND=hashing $(PY) -m eval.run_eval --provider fake
icons:
	$(PY) extension/icons/make_icons.py

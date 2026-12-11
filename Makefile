.PHONY: setup data ingest run-mcp run-ui eval test clean

VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/pytest
STREAMLIT := $(VENV)/bin/streamlit

setup:
	@if [ ! -x "$(PYTHON)" ]; then rm -rf "$(VENV)" && python3 -m venv "$(VENV)"; fi
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@if [ ! -f ".env" ]; then cp .env.example .env; fi
	$(PYTHON) scripts/generate_synthetic_data.py

data:
	$(PYTHON) scripts/generate_synthetic_data.py

ingest:
	$(PYTHON) scripts/ingest_manuals.py

run-mcp:
	PYTHONPATH=. $(PYTHON) -m src.mcp_server.server

run-ui:
	PYTHONPATH=. $(STREAMLIT) run src/app/streamlit_app.py --server.headless true

eval:
	PYTHONPATH=. $(PYTHON) eval/run_eval.py

test:
	PYTHONPATH=. $(PYTEST) -v tests/

clean:
	rm -rf data/chroma_db/* data/audit_log.jsonl data/checkpoints.sqlite eval/results/*

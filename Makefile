PYTHON ?= python

.PHONY: run skip-train test lint dashboard api monitor

run:
	$(PYTHON) run_pipeline.py

skip-train:
	$(PYTHON) run_pipeline.py --skip-train

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m black --check src dashboard tests

dashboard:
	streamlit run dashboard/app.py

api:
	uvicorn src.api:app --host 0.0.0.0 --port 8000

monitor:
	$(PYTHON) -m src.monitoring

.PHONY: verify test lint boundaries build-frontend run

verify: boundaries lint test build-frontend

boundaries:
	.venv/bin/python scripts/check_boundaries.py

lint:
	.venv/bin/ruff check backend tests scripts run.py

test:
	.venv/bin/pytest -q

build-frontend:
	cd frontend && npm run typecheck && npm run build

run:
	.venv/bin/python run.py

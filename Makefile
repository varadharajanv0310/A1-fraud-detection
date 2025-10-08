PY=.venv/Scripts/python.exe

setup:
	python -m venv .venv
	$(PY) -m pip install -r requirements.txt
	docker compose up -d db redis

seed:
	$(PY) -m app.bootstrap

dev:
	$(PY) -m uvicorn app.api:app --host 0.0.0.0 --port 8001

dev-web:
	cd dashboard && npm run dev

replay:
	$(PY) -m app.replay --n 2000 --rate 200

drift:
	$(PY) -m app.replay --n 1500 --drift 3.0

test:
	$(PY) -m pytest

verify:
	$(PY) scripts/verify.py

lint:
	$(PY) -m ruff check app tests scripts

.PHONY: setup seed dev dev-web replay drift test verify lint

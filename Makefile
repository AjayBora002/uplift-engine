.PHONY: setup download ingest train evaluate policy api dashboard test docker-up docker-down

setup:
	python -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt && pip install -e .

download:
	python scripts/download_data.py

ingest:
	python scripts/ingest.py --rows 1000000

train:
	python scripts/train.py --model all --sample-rows 500000

evaluate:
	python scripts/evaluate.py --model-path artifacts/models/latest/model.joblib

policy:
	python scripts/run_policy_simulation.py \
		--model-path artifacts/models/latest/model.joblib \
		--budget 100000 \
		--cost-per-contact 2.0 \
		--profit-per-conversion 40.0

api:
	uvicorn uplift_engine.serving.api:app --reload --port 8000

dashboard:
	streamlit run src/uplift_engine/dashboard/app.py

test:
	python -m pytest -q

docker-up:
	docker compose up --build

docker-down:
	docker compose down
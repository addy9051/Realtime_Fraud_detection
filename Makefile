.PHONY: setup infra-up infra-down ingest stream test clean

# ── Setup ──────────────────────────────────────────────
setup:
	pip install -r requirements.txt
	pip install -e .
	@echo "✅ Dependencies installed"

# ── Infrastructure ─────────────────────────────────────
infra-up:
	docker-compose up -d
	@echo "⏳ Waiting for services to be healthy..."
	@timeout /t 15 /nobreak > nul 2>&1 || sleep 15
	@echo "✅ Infrastructure is up"

infra-down:
	docker-compose down
	@echo "✅ Infrastructure stopped"

infra-reset:
	docker-compose down -v
	@echo "✅ Infrastructure stopped and volumes removed"

# ── Data Pipeline ──────────────────────────────────────
ingest:
	python -m src.ingestion.paysim_generator --output data/raw/paysim_sample.csv --num-records 10000
	@echo "✅ Sample data generated"

stream:
	python -m src.streaming.kafka_producer --source data/raw/paysim_sample.csv --rate 100
	@echo "✅ Streaming started"

consume:
	python -m src.streaming.kafka_consumer --timeout 60

# ── Database ───────────────────────────────────────────
db-init:
	python -m src.storage.postgres_client --init
	@echo "✅ Database tables created"

# ── Testing ────────────────────────────────────────────
test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=src --cov-report=html

# ── Cleanup ────────────────────────────────────────────
clean:
	@if exist data\raw\*.csv del data\raw\*.csv
	@if exist data\processed\*.parquet del data\processed\*.parquet
	@if exist __pycache__ rd /s /q __pycache__
	@echo "✅ Cleaned"

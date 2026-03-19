# Real-Time Anti Money Laundering Detection System

An end-to-end AML detection platform combining **streaming data ingestion**, **ensemble ML models**, **graph analytics**, and **LLM-powered compliance agents** for real-time suspicious transaction detection.

---

## 🏗️ Architecture

The system follows a **7-layer architecture**:

| Layer | Component | Technologies |
|-------|-----------|-------------|
| **1** | Data Ingestion Sources | PaySim, IBM AMLSim, Elliptic, AMLNet |
| **2** | Real-time Streaming | Apache Kafka, Flink, Spark Structured Streaming |
| **3** | Feature Engineering | Transaction, Graph, and Behavioural features |
| **4** | ML Detection Models | XGBoost/RF, GNN/GCN, Autoencoder, Transformer/LSTM |
| **5** | Ensemble Scoring & Risk Engine | Weighted ensemble, Risk score (0–100), Alert thresholds |
| **6** | AI Strategy Agent (LLM) | Alert triage, SAR drafting, Regulatory Q&A |
| **7** | Output & Compliance | Analyst dashboard, SAR filings, FATF reports, Audit trail |

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Docker & Docker Compose (for infrastructure services)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
pip install -e .
```

### 2. Start Infrastructure
```bash
docker-compose up -d
```
This starts: **Kafka**, **PostgreSQL**, **Neo4j**, and **MLflow**.

### 3. Initialize Databases
```bash
python -m src.storage.postgres_client --init
python -m src.storage.neo4j_client --init
```

### 4. Generate Sample Data
```bash
python -m src.ingestion.paysim_generator --output data/raw/paysim_sample.csv --num-records 10000
```

### 5. Stream to Kafka
```bash
python -m src.streaming.kafka_producer --source data/raw/paysim_sample.csv --rate 100
```

### 6. Consume & Process
```bash
python -m src.streaming.kafka_consumer --timeout 60
```

### 7. Run CEP Pattern Detection
```bash
python -m src.streaming.flink_processor --sample 5000
```

---

## 📁 Project Structure

```
├── config/                     # YAML configuration
│   ├── kafka.yaml              # Kafka broker & topic settings
│   ├── database.yaml           # PostgreSQL & Neo4j connections
│   └── mlflow.yaml             # Experiment tracking config
├── src/
│   ├── ingestion/              # Layer 1: Data sources
│   │   ├── schema.py           # Pydantic data models (Transaction, Account, Alert)
│   │   ├── paysim_generator.py # Synthetic AML data generator
│   │   └── data_downloader.py  # Download public AML datasets
│   ├── streaming/              # Layer 2: Real-time pipeline
│   │   ├── kafka_producer.py   # Publish transactions to Kafka
│   │   ├── kafka_consumer.py   # Consume & process with windowed aggregation
│   │   └── flink_processor.py  # CEP engine (6 AML pattern detectors)
│   ├── storage/                # Database layer
│   │   ├── models.py           # SQLAlchemy ORM (transactions, accounts, alerts, audit)
│   │   ├── postgres_client.py  # PostgreSQL CRUD & analytics
│   │   └── neo4j_client.py     # Graph queries (chains, cycles, counterparties)
│   ├── features/               # Layer 3: Feature engineering (Phase 2)
│   ├── models/                 # Layer 4: ML models (Phase 3)
│   ├── scoring/                # Layer 5: Ensemble scoring (Phase 4)
│   ├── agent/                  # Layer 6: AI agent (Phase 5)
│   └── api/                    # Layer 7: API & dashboard (Phase 5–6)
├── tests/                      # Unit tests
├── docker-compose.yaml         # Infrastructure services
├── requirements.txt            # Python dependencies
└── Makefile                    # Development commands
```

## 🔍 AML Pattern Detection

The CEP engine detects these AML typologies in real-time:

| Pattern | Description | Trigger |
|---------|-------------|---------|
| **Structuring** | Splitting amounts below CTR ($10K) threshold | 3+ txns between $7K–$10K in 24h |
| **Rapid Movement** | Fast fund transfer across accounts | 5+ txns in 15 minutes |
| **Fan-Out** | One sender → many receivers | 5+ unique recipients in 1 hour |
| **Fan-In** | Many senders → one receiver | 5+ unique senders |
| **Large Cash-Out** | Anomalous cash withdrawals | Single CASH_OUT ≥ $50K |
| **Dormant Activation** | Suddenly active dormant account | 30+ days dormant, then active |

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=src --cov-report=html
```

## 🔧 Makefile Commands

| Command | Description |
|---------|-------------|
| `make setup` | Install dependencies |
| `make infra-up` | Start Docker infrastructure |
| `make infra-down` | Stop Docker infrastructure |
| `make ingest` | Generate sample data |
| `make stream` | Stream data to Kafka |
| `make test` | Run tests |
| `make clean` | Clean generated files |

## 📊 Infrastructure Services

| Service | Port | URL |
|---------|------|-----|
| Kafka | 9092 | `localhost:9092` |
| PostgreSQL | 5432 | `localhost:5432` |
| Neo4j Browser | 7474 | http://localhost:7474 |
| Neo4j Bolt | 7687 | `bolt://localhost:7687` |
| MLflow | 5000 | http://localhost:5000 |

## 📅 Roadmap

- **Phase 1** ✅ Foundation & Infrastructure (Weeks 1–4)
- **Phase 2** ⬜ Feature Engineering & EDA (Weeks 5–8)
- **Phase 3** ⬜ ML Model Development & Training (Weeks 9–14)
- **Phase 4** ⬜ Ensemble Scoring & Risk Engine (Weeks 15–17)
- **Phase 5** ⬜ AI Strategy Agent Development (Weeks 18–22)
- **Phase 6** ⬜ Production Deployment & MLOps (Weeks 23–26)

---

## License

See [LICENSE](./LICENSE) for details.
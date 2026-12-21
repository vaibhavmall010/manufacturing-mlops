# Manufacturing MLOps Pipeline

End-to-end MLOps pipeline for CNC tool wear prediction.
Covers the full ML lifecycle: data ingestion, validation, feature engineering,
experiment tracking, model registry, REST serving, drift monitoring, and CI/CD.

---

## Why this project matters in German industry

MLOps is the gap between data science teams that build models and engineering teams
that need them running reliably in production. Companies like Siemens, Bosch, and
Continental are actively hiring engineers who can close that gap — people who think
beyond Jupyter notebooks and understand pipelines, model registries, drift detection,
and deployment. This project demonstrates every component of a production-grade
ML system applied to a real manufacturing problem.

---

![Dashboard](asset/dashboard_demo.png)


## Architecture

```
[Stage 1] Data Ingestion + Validation
          Great Expectations-style schema checks, null rate validation, range checks
          |
          v
[Stage 2] Feature Engineering + Feature Store
          Time-domain, FFT, cross-operation features | Versioned parquet storage
          |
          v
[Stage 3] Model Training + Experiment Tracking
          RF, XGBoost, SVM | GridSearchCV | MLflow run logging
          |
          v
[Stage 4] Model Evaluation + Registry
          F1 quality gate | MLflow Model Registry | Staging -> Production promotion
          |
          v
[Stage 5] Model Serving
          FastAPI REST API | /predict | /predict/batch | /model/info
          |
          v
[Stage 6] Drift Monitoring
          PSI + KS-test per feature | HTML drift reports | Retraining alerts
          |
          v
[Stage 7] Orchestration Dashboard
          Streamlit | Experiment history | Drift status | One-click retraining
```

---

## Quickstart

### Local

```bash
# 1. Clone and install
git clone https://github.com/vaibhavmall010/manufacturing-mlops
cd manufacturing-mlops
pip install -r requirements.txt

# 2. Run the full pipeline (all 6 stages, approx 2-3 minutes)
python run_pipeline.py

# 3. Launch the dashboard
streamlit run dashboard/app.py

# 4. Start the prediction API (separate terminal)
uvicorn pipeline.serve:app --host 0.0.0.0 --port 8000

# 5. Launch the MLflow UI (separate terminal)
mlflow ui --backend-store-uri sqlite:///models/mlflow.db --port 5000
```

### Docker Compose (all services at once)

```bash
docker-compose up --build
```

| Service | URL |
|---------|-----|
| MLOps Dashboard | http://localhost:8501 |
| Prediction API | http://localhost:8000/docs |
| MLflow UI | http://localhost:5000 |

---

## Project structure

```
manufacturing_mlops/
├── pipeline/
│   ├── ingest.py          # Stage 1 — data ingestion and schema validation
│   ├── features.py        # Stage 2 — feature engineering and feature store
│   ├── train.py           # Stage 3 — MLflow experiment tracking
│   ├── evaluate.py        # Stage 4 — model registry and promotion
│   ├── serve.py           # Stage 5 — FastAPI prediction service
│   └── monitor.py         # Stage 6 — PSI and KS drift detection
├── dashboard/
│   └── app.py             # Stage 7 — Streamlit MLOps dashboard
├── tests/
│   └── test_pipeline.py   # pytest test suite (30+ tests)
├── data/
│   ├── raw/               # validated sensor batches (parquet)
│   ├── feature_store/     # versioned feature matrices (parquet + manifest)
│   └── drift_reports/     # HTML drift reports + JSON alerts
├── models/
│   ├── mlflow.db          # MLflow SQLite backend
│   ├── registry_info.json # current production model metadata
│   └── pipeline.log       # full pipeline execution log
├── .github/workflows/
│   └── ci.yml             # GitHub Actions CI/CD
├── run_pipeline.py        # one-command full pipeline runner
├── Dockerfile
└── docker-compose.yml
```

---

## Pipeline stages in detail

### Stage 1 — Data Ingestion and Validation
Schema validation against defined column types, value ranges, and null thresholds.
Rejects bad batches before they enter training. Saves validated batches with
timestamped filenames and JSON validation reports for audit.

### Stage 2 — Feature Engineering and Feature Store
Extracts 68 features per cut: 8 time-domain statistics and 5 frequency-domain
characteristics for each of 5 sensor channels (65), plus 3 cross-operation
rolling features. The feature version hash covers column names and values.
A fixed, stratified 20% of cuts is held out from training for Stage 4.
Saves versioned parquet files with feature manifests — so every training run
knows the exact feature version it was trained on.

### Stage 3 — Model Training with MLflow
Trains Random Forest, XGBoost, and SVM in parallel.
Every run is logged to MLflow with all hyperparameters, metrics, confusion matrices,
feature importance charts, and the model artifact itself.
GridSearchCV finds the best hyperparameters for each model type.

### Stage 4 — Model Registry Promotion
Selects the run with the best CV F1-macro. Checks it against a configurable
quality gate (default F1 >= 0.80). Registers it in the MLflow Model Registry,
stages it as Staging, validates it on the held-out cuts that training never
saw (logged as `holdout_f1_macro`), then promotes to Production. If the
gate or the hold-out check fails, or validation cannot run, nothing is promoted. Previous Production versions are archived automatically.

### Stage 5 — FastAPI Prediction Service
Loads the Production model from the MLflow Registry at startup.
Exposes /predict for single-cut inference and /predict/batch for bulk
prediction. Each response includes wear class, confidence, probabilities,
and a recommended maintenance action.

### Stage 6 — Drift Monitoring
Computes Population Stability Index (PSI) and Kolmogorov-Smirnov test
for every feature comparing the training distribution to incoming production data.
Generates an HTML drift report. Sets a retraining flag if more than 30% of
features drift beyond threshold. Simulates realistic production drift by
shifting vibration and temperature distributions.

### Stage 7 — MLOps Dashboard
Streamlit dashboard with four tabs: experiment history with F1 trend chart,
drift monitor with gauge chart and inline HTML report, feature store version
history, and a pipeline control panel with one-click full retraining trigger.

---

## API endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Liveness check |
| GET | /model/info | Current production model metadata |
| GET | /model/features | Ordered feature list for prediction |
| POST | /predict | Single cut wear prediction |
| POST | /predict/batch | Batch prediction |

### Example prediction request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [55.2, 1.4, 1.9, 47.0, 305.0, ...], "cut_id": "cut_001"}'
```

### Example response

```json
{
  "cut_id": "cut_001",
  "prediction": "Moderate Wear",
  "prediction_idx": 1,
  "confidence": 0.8712,
  "probabilities": {"Fresh": 0.0801, "Moderate Wear": 0.8712, "Worn": 0.0487},
  "recommended_action": "Schedule inspection within next 50 operations.",
  "model_version": "3",
  "timestamp": "2026-04-15T14:32:07Z"
}
```

---

## Running tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=pipeline --cov-report=term-missing

# Run specific test class
pytest tests/test_pipeline.py::TestDriftMonitoring -v
```

---

## Key design decisions

**Why MLflow for experiment tracking?**
MLflow is the industry standard for ML experiment tracking in German manufacturing
companies (Siemens, Bosch, Continental all use it or its equivalent). It provides
a queryable run history, artifact storage, and a model registry with stage
transitions — replacing ad-hoc experiment spreadsheets with a reproducible audit trail.

**Why PSI and KS-test for drift detection?**
PSI is the standard drift metric in production ML systems because it captures
distribution shifts that would not be visible in mean or variance alone.
KS-test provides a statistically grounded complement — the combination of both
reduces false positives. Together they cover the two most common failure modes:
gradual distribution shift (PSI) and sudden distribution change (KS).

**Why a feature store with versioning?**
Without versioned features, it is impossible to reproduce a model training run
exactly. The manifest records the feature hash alongside the training data tag,
ensuring that if a model needs to be audited or compared against a newer version,
the exact feature set used is available.

**Why FastAPI over Flask?**
FastAPI provides automatic OpenAPI documentation at /docs, async support,
Pydantic request validation, and significantly better performance under load.
For a manufacturing API serving real-time inference requests, these are
production requirements, not nice-to-haves.

---

## Industry relevance

This pipeline architecture maps directly to MLOps implementations at:

- Siemens — MindSphere industrial AI deployment pipelines
- Bosch — AI for manufacturing quality prediction systems
- Continental — Predictive maintenance model management
- Capgemini / MHP — Industry 4.0 consulting delivery frameworks

---

## Author

Vaibhav Mall
M.Sc. Digital Engineering, RWTH Aachen
Master Thesis Researcher at Fraunhofer IPT
[linkedin.com/in/mallvaibhav](https://linkedin.com/in/mallvaibhav) | [github.com/vaibhavmall010](https://github.com/vaibhavmall010)

---

## License

MIT

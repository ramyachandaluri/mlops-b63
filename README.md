# SET 07 – Predicting Network Latency Breaches During Online Examinations

## Objective
Predict whether a campus network segment will breach its service latency limit in the next 15 minutes.

## Reproducible setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python flow.py
```
`flow.py` runs data generation and model development through Prefect. Alternatively run `python generate_data.py` then `python train.py`.

## Repository structure
- `generate_data.py`: deterministic V1/V2 synthetic generation.
- `data/raw/`: retained original datasets.
- `data/processed/`: per-version 60/20/20 splits and reusable feature store.
- `src/features.py`: shared feature engineering used during training and inference.
- `train.py`: Logistic Regression, tuned Random Forest and HistGradientBoosting; validation-only selection; locked test evaluation.
- `artifacts/`: fitted pipeline, baseline, comparison and evaluation JSON.
- `flow.py`: Prefect workflow.
- `api.py`: FastAPI `/health` and `/predict`.
- `predict.py`: CSV batch inference.
- `tests/`: valid/invalid input checks.
- `.github/workflows/ci.yml`: GitHub Actions tests.

## Feature engineering
1. `session_capacity_pressure = concurrent_sessions / available_capacity`
2. `loss_traffic_interaction = (packet_loss / 8) * (background_traffic / 300)`

The same `FeatureBuilder` and preprocessing pipeline are serialized with the model and reused at inference. `record_id` is excluded from all model inputs.

## Data split and selection
Each version is independently split using stratification and `random_state=21`: 60% training, 20% validation, 20% locked test. Candidate selection uses validation macro F1 only. The selected pipeline is refitted on train + validation and evaluated once on each locked test partition and the pooled locked test set.

## MLflow
Training logs data versions, feature set, model parameters and validation metrics. It registers the final model as `SET07_NetworkLatencyBreach` when MLflow is installed and the local tracking store is writable. Start the UI:
```bash
mlflow ui --backend-store-uri ./mlruns
```
Open `http://127.0.0.1:5000`.

## API
Start:
```bash
uvicorn api:app --reload
```
Health:
```bash
curl http://127.0.0.1:8000/health
```
Two valid predictions (PowerShell/curl or any REST client):
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "[{\"concurrent_sessions\":850,\"uplink_utilization\":92,\"available_capacity\":250,\"packet_loss\":5.2,\"background_traffic\":250,\"access_point_load\":88,\"redundancy_available\":0,\"exam_session\":1},{\"concurrent_sessions\":120,\"uplink_utilization\":25,\"available_capacity\":900,\"packet_loss\":0.2,\"background_traffic\":20,\"access_point_load\":25,\"redundancy_available\":1,\"exam_session\":0}]"
```
Invalid request (packet loss > 8):
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "[{\"concurrent_sessions\":500,\"uplink_utilization\":70,\"available_capacity\":500,\"packet_loss\":9,\"background_traffic\":100,\"access_point_load\":50,\"redundancy_available\":1,\"exam_session\":1}]"
```
FastAPI returns a validation error for the invalid request. No Swagger UI is needed.

## Batch predictions
```bash
python predict.py --input data/raw/network_latency_v2.csv --output predictions.csv
```
The output has `record_id,prediction` (0/1).

## CI/CD
GitHub Actions installs dependencies, generates valid datasets, trains and runs valid/invalid tests on every push and pull request.

## Freeze and submission
Commit the selected `artifacts/network_latency_pipeline.joblib`, raw CSVs, feature store, source, MLflow evidence (`mlruns/` can be exported separately), evaluation JSON and PDF report. Do not retrain after final evidence is captured. Update this README with your actual GitHub repository URL after pushing.

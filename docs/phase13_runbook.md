# Phase 13 - monitoring, alerts and retraining

## The loop
1. The API writes one line per prediction to `logs/predictions/` and exposes live numbers at `/metrics`.
2. Prometheus collects the live numbers; Grafana draws them; Alertmanager shows the alerts (`docker/monitoring/alerts.yml`).
3. Once a day Prefect runs **monitoring-check**: it compares the last 7 days of predictions with what the production model produced on the validation images (the reference), computes drift (PSI, KS test, proportions), writes a report (also Evidently's HTML report), shows it under Prefect > Artifacts, and pushes the result to Prometheus.
4. If the drift is large, enough labelled pictures wait in `data/feedback/labelled`, or the model is older than 90 days, it **recommends retraining**. The run pauses in Prefect: press Resume, tick `approve`, type your name. Reject = no retraining.
5. Approval starts data > train on Kaggle > compare > register. A better model still waits as `pending-approval` until you approve the registry step: production never changes by itself.

Thresholds are in `configs/monitoring_config.yaml`.

## First-time setup
```powershell
cd D:\AI_Road_Sign_MLOps_Fresh
.\.venv\Scripts\Activate.ps1
Expand-Archive -Path "$env:USERPROFILE\Downloads\phase13_monitoring.zip" -DestinationPath . -Force
Add-Content requirements.txt "`n-r requirements-monitoring.txt"
python -m pip install -r requirements-monitoring.txt -r requirements-dashboard.txt
python -m pytest -q tests/test_monitoring.py tests/test_monitoring_flow.py tests/test_docker_store.py tests/test_docker.py tests/test_dashboard.py tests/test_deployments.py tests/test_requirements.py
python -m src.monitoring.run --build-reference
```
`--build-reference` needs the saved validation predictions of the production model (they exist after the comparison step).

## Try it now
```powershell
python -m src.serving.run                  # window 1: the API (or: docker compose up -d)
# send some pictures through the dashboard (Detect > Batch), at least 30 in total
python -m src.monitoring.run               # window 2: the check; prints the status and writes the report
```
Report: `artifacts\monitoring\reports\<time>\monitoring_report.md` (and `evidently_drift.html`). The dashboard has a **Monitoring** page.
With fewer than 30 pictures in the last 7 days the check says "too little data" and recommends nothing.

## Monitoring tools in Docker (about 1 GB of memory)
```powershell
docker compose --profile monitoring up -d
```
Grafana http://localhost:3000 (user admin, password `admin` unless GRAFANA_PASSWORD is set in a .env file; dashboard "Road-sign reflectivity: service and model")
Prometheus http://localhost:9090 (Status > Rules shows the alerts) - Alertmanager http://localhost:9094 (port 9093 is reserved by Windows on some laptops).
Close the training servers first on an 8 GB laptop.

Alerts show in Alertmanager and Grafana. To receive email too, fill in the `email` receiver in `docker/monitoring/alertmanager.yml`.

## MLflow and Prefect in Docker (optional)
```powershell
python -m src.tracking.docker_store        # a copy of the MLflow store with paths the container understands (the original is untouched)
docker compose --profile mlops up -d
```
Stop the program versions first (they use the same ports 5000 and 4200). The container MLflow shows your runs and models; new training still writes to the normal store on the laptop. Prefect in Docker is a fresh server: run `python -m src.orchestration.deployments` on the laptop to publish the run buttons to it.

## Answering a recommendation without Prefect
`python -m src.monitoring.run --approve artifacts\monitoring\decisions\<file>.json --by <your name>` (or `--reject`). This only records the answer; the Prefect run is what starts retraining.

## Limits to know
- Drift is judged on the production model's own outputs and on picture size; no ground truth is needed, but it cannot say the model is *wrong*, only that its world changed.
- The reference comes from the validation pictures (153), so small shifts are not detectable.
- Alert delivery is Alertmanager's screen until email is configured.

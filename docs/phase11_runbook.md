# Phase 11 - the dashboard (Streamlit)

The dashboard only talks to the prediction API (Phase 10). It never loads a model itself.

## Install (once)
```powershell
cd D:\AI_Road_Sign_MLOps_Fresh
.\.venv\Scripts\Activate.ps1
Expand-Archive -Path "$env:USERPROFILE\Downloads\phase11_dashboard_complete.zip" -DestinationPath . -Force
if (Test-Path src\dashboard\pages) { Remove-Item -Recurse -Force src\dashboard\pages }   # old folder name, replaced by views
python -m pip install -r requirements-dashboard.txt
Add-Content requirements.txt "`n-r requirements-dashboard.txt"                           # only if the line is not there yet
python -m pytest -q tests/test_dashboard.py tests/test_serving.py tests/test_requirements.py
```

## Run (two windows)
```powershell
python -m src.serving.run        # window 1: the API, http://127.0.0.1:8000  (docs at /docs)
python -m src.dashboard.run      # window 2: the dashboard, http://localhost:8501
```
Restart the API after installing: it gains the /predict/batch endpoint.

## Pages
- Detect: Single picture or Batch (many pictures or a zip, up to the limits in configs/dashboard_config.yaml). Downloads: annotated PNG, zip of annotated pictures, CSV, JSON and a PDF report.
- Compare models: one picture through two models (own confidence or a shared slider), differences listed, PDF report.
- Model info, Performance, Data and limits: read from the model cards in the registry.
- Service: API status, models served, Reload after a promotion, links to MLflow and Prefect.

## Settings
- configs/dashboard_config.yaml: API address (or the environment variable ROAD_SIGN_API_URL), pictures per run, zip size, review threshold, links.
- configs/serving_config.yaml: limits.max_batch_files (pictures per /predict/batch request).
- .streamlit/config.toml: colours and server options.

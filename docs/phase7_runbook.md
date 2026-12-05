# Phase 7 runbook: training, tracking, dashboards

Everything runs from the project folder with the venv active.

| What | Command |
|---|---|
| Check data, credentials and Kaggle login | `python -m src.orchestration.run --check` |
| Open the dashboards (MLflow and Prefect) | `python -m src.orchestration.dashboards` |
| Short run that proves the whole chain | `python -m src.orchestration.run --profile smoke` |
| Full run: 3 seeds, both architectures | `python -m src.orchestration.run --profile full` |
| Use finished outputs (Colab or manual Kaggle) | `python -m src.orchestration.run --profile full --outputs-dir D:\colab_outputs` |

Dashboards: MLflow http://127.0.0.1:5000 (runs, metrics per epoch, weights), Prefect http://127.0.0.1:4200 (pipeline runs, stages, logs).
Start the dashboards first and the pipeline run appears in Prefect live.

Secrets live in `.env` only: `KAGGLE_USERNAME` and `KAGGLE_API_TOKEN`.

New data: `python -m src.ingestion.import_folder ...`, `dvc commit -f ingest`, `dvc repro`, then run the pipeline again.
Only changed packages are uploaded to Kaggle (checksums in `runs/kaggle/state.json`).

Outputs: `runs/kaggle/<tag>/outputs` (weights, logs, jobs_status.json), reports in `artifacts/reports/evaluation` and
`artifacts/reports/training_summary_<tag>.md`. Evaluation uses the validation split only.

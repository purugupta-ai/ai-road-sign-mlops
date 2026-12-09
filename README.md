# AI Road Sign Reflectivity: an end-to-end MLOps project

[![CI](https://github.com/purugupta-ai/ai-road-sign-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/purugupta-ai/ai-road-sign-mlops/actions/workflows/ci.yml)
[![Docker](https://github.com/purugupta-ai/ai-road-sign-mlops/actions/workflows/docker.yml/badge.svg)](https://github.com/purugupta-ai/ai-road-sign-mlops/actions/workflows/docker.yml)

Detects road signs in a photo and classifies each one as **Reflective** or **Non-Reflective** (visible reflectivity-related appearance from RGB images).

> **Note:** this system estimates visible appearance only. It does not measure physical retroreflectivity (RA), which requires a calibrated retroreflectometer.

The point of the project is the **whole MLOps pipeline**, built so that it runs on an ordinary laptop (no GPU, 8 GB RAM) while still covering every stage: data, validation, training, tracking, model registry, serving, a dashboard, monitoring, alerts, retraining with human approval, Docker and CI/CD.

## Two architectures, compared in every phase

| | Architecture 1 | Architecture 2 |
|---|---|---|
| Idea | one YOLO26s model that finds the sign and decides the class in one step | a YOLO26s one-class **sign finder**, then a ConvNeXt-Tiny classifier on each cropped sign |
| Classes | Reflective, Non-Reflective | Reflective, Non-Reflective |

Both go through the same data split (fixed seed, never re-shuffled), the same evaluation and the same registry gates. The registry holds them as `road-sign-arch1-yolo26s` and `road-sign-arch2-two-stage`; the one with the alias `production` is what the API serves, the other is the `challenger`. A new model replaces production only after a person approves it **and** it beats the current one on validation F1 by a set margin.

## How it fits together

```mermaid
flowchart LR
    R[Roboflow dataset] --> V[Validate and curate<br/>quality, duplicates, bias]
    V --> S[Frozen train / val / test split<br/>DVC versioned]
    S --> K[Training on Kaggle GPU<br/>started by Prefect]
    K --> M[(MLflow<br/>runs and registry)]
    M --> C[Compare both architectures<br/>gates + approval]
    C --> P[Registry alias: production]
    P --> A[Prediction API<br/>FastAPI]
    A --> D[Streamlit dashboard<br/>single, batch, PDF report]
    A --> L[(Prediction logs)]
    L --> O[Monitoring check<br/>drift: PSI, KS, Evidently]
    O --> G[Prometheus, Grafana,<br/>Alertmanager]
    O -->|recommend retraining| H{Person approves?}
    H -->|yes| K
```

## What is in the repository

| Area | What it does | Where |
|---|---|---|
| Data | Roboflow ingestion, validation (annotations, geometry, duplicates, label consistency, bias), curation, letterboxing, frozen split | `src/ingestion`, `src/validation`, `src/processing`, `src/data_splitting` |
| Models | both architectures, baselines, evaluation and comparison | `src/models`, `src/training`, `src/evaluation` |
| Orchestration | Prefect flows and deployments: data, training on Kaggle, comparison, registry, tuning, monitoring; reports published as Prefect artifacts | `src/orchestration` |
| Tracking and registry | MLflow runs, versioned models, aliases, promotion gates | `src/tracking`, `src/registry` |
| Serving | FastAPI: `/predict`, `/predict/image`, `/predict/batch`, `/health`, `/ready`, `/metrics`; upload limits, optional API key, prediction logging | `src/serving` |
| Dashboard | Streamlit: detect (one or many pictures), compare models, model information, performance, monitoring, service status, PDF reports | `src/dashboard` |
| Monitoring | per-picture features, drift tests, Evidently report, retraining recommendation that waits for approval, alert rules, Grafana dashboard | `src/monitoring`, `docker/monitoring` |
| Docker | API, dashboard, MLflow, Prefect, Prometheus, Grafana, Alertmanager, Pushgateway in one compose file, run in groups that fit a small laptop | `docker/`, `docker-compose.yml` |
| CI/CD | GitHub Actions: tests, secret scan, compose and monitoring-config checks, image build and smoke test, image publishing on version tags | `.github/` |
| Operations | automatic deployment after a promotion (bundle export, API reload, version check), one-command rollback, backup of MLflow, models, reports and DVC data | `src/registry/deploy.py`, `src/registry/rollback.py`, `src/ops`, `scripts/` |
| Tests | about 420 unit tests that need no data, models or keys | `tests/` |

## Quick start

The data and the trained models are **not** in this repository (the data comes from a Roboflow project and is versioned with DVC; models live in the MLflow registry). What anyone can do from a fresh clone:

```bash
python -m venv .venv
. .venv/bin/activate                  # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q                   # the whole test suite, no data needed
```

### Setting the project up on a new machine

1. Install Python 3.12, Git and Docker Desktop (WSL2 backend; give it 3 GB in `.wslconfig`, see `docker/wslconfig.example`).
2. Clone the repository, create the environment and install (commands above).
3. Copy `.env.example` to `.env` and fill in the Roboflow and Kaggle values. The file is ignored by Git; never commit it.
4. Get the data: `dvc pull` (needs the DVC remote, a local folder by default; see `.dvc/config`), or press **data** in Prefect to download it from Roboflow again.
5. Get a model: either train (Prefect **full-pipeline**), or restore the MLflow database and `mlruns` folder from a backup (`docs/phase14_runbook.md`, section Backup).
6. Export the model bundle and start everything, as below.

On the project's own machine, with the data and a trained model in place:

```powershell
python -m src.serving.run --export-bundle     # once, and after every promotion: the model folder the API container reads
.\scripts\start_all.ps1                       # starts everything, waits until healthy, opens the pages
python scripts\e2e_check.py                   # one line per part of the pipeline: PASS, FAIL or SKIP
.\scripts\stop_all.ps1                        # stops everything, keeps the data
```

| Service | Address |
|---|---|
| Dashboard (start here) | http://localhost:8501 |
| Prediction API docs | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prefect | http://localhost:4200 |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |
| Alertmanager | http://localhost:9094 |

Every day of use: **Docker Desktop first, then `.\scripts\start_all.ps1`**. Day-to-day commands:

| What | Command |
|---|---|
| Check the whole pipeline | `python scripts\e2e_check.py` |
| Back up MLflow, models, reports and data | `.\scripts\backup.ps1` (weekly automatically: `.\scripts\schedule_backup.ps1`) |
| Go back to an earlier model version | `python -m src.registry.rollback --list`, then `--model arch1 --to 1 --yes` |
| Is the pipeline worker (schedules, Run buttons) alive | `python -m src.orchestration.worker status` |
| Start everything at sign-in (optional) | `.\scripts\install_autostart.ps1` |

Everything is bound to `127.0.0.1`, runs as a non-root user and has a memory limit. The full stack needs about 1.8 GB of memory in Docker.

Step-by-step guides for each phase are in [`docs/`](docs/): [Docker](docs/phase12_runbook.md), [monitoring and retraining](docs/phase13_runbook.md), [CI/CD and the end-to-end check](docs/phase14_runbook.md).

## Design decisions worth knowing

- **Reproducible and frozen.** The train/validation/test split uses a fixed seed and is never regenerated; every model is evaluated on the same pictures.
- **Training on Kaggle, everything else on the laptop.** Prefect starts a Kaggle GPU run through the Kaggle API, waits for it and brings the results back into MLflow.
- **Production never changes by itself.** Promotion needs a person's approval and a minimum validation-F1 gain; retraining recommended by monitoring also waits for an approval in Prefect.
- **Monitoring without labels.** Drift is judged on the production model's own outputs and on picture properties (size, shape, share of empty results) against what the model produced on the validation pictures. It can say that the model's world changed, not that the model is wrong.
- **Images contain code only.** The model bundle is mounted into the API container read-only; no data, keys or MLflow store are baked into an image.
- **Secrets stay local.** Kaggle and Roboflow credentials are read from an untracked `.env` file; CI scans the full history for leaked keys.

## Known limitations

- Small or far-away signs are detected less reliably. A higher input resolution (960 px) was tried and gave no clear gain; the real fix is more training pictures of small signs.
- The classes describe **visible** appearance. Real retroreflectivity needs a retroreflectometer.
- The validation set (153 pictures) is small, so small differences between models are not statistically meaningful, and the drift reference is correspondingly coarse.
- Monitoring thresholds are starting values; tune them in `configs/monitoring_config.yaml` once real traffic exists.

## Demonstration and roadmap

- [`docs/DEMO.md`](docs/DEMO.md): a step-by-step guide for presenting the project, with what to start, what to click and what to say.
- [`docs/OPEN_ITEMS.md`](docs/OPEN_ITEMS.md): the work that is on hold (more small-sign data, an optional React front end) and a few known manual steps.

## Project status

Phases 0 to 14 are complete: data pipeline, validation, training, tracking, registry, serving, dashboard, Docker, monitoring and retraining approval, and CI/CD.

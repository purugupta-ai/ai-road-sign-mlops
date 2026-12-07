# Phase 12 - Docker

Everything is in `docker-compose.yml`, in three groups (profiles) so an 8 GB laptop never runs it all at once:

| group | start with | services |
|---|---|---|
| core | `docker compose up --build -d` | api, dashboard |
| monitoring (Phase 13) | `docker compose --profile monitoring up -d` | Prometheus, Alertmanager, Pushgateway, Grafana |
| mlops | `docker compose --profile mlops up -d` | MLflow, Prefect |

Training on Kaggle and the scheduled deployments process stay on the laptop: they need your Kaggle login and project folder.

## How the container gets its model (no MLflow inside)
`python -m src.serving.run --export-bundle` copies the model versions that hold the aliases `production` and `challenger` into `runs\serving_cache` and writes `aliases.json` there. That folder is mounted read-only at `/models`. The service checks every file against the checksum in its model card, exactly as before.
After a promotion in the registry: export the bundle again, then `docker compose restart api` (or press Reload on the dashboard's Service page).

## Before anything: what your laptop can do (see artifacts\reports\docker_feasibility.txt)
- Windows 10 build 19045, virtualisation on: WSL 2 is possible.
- About 8 GB RAM: workable only with limits. Close the training servers (MLflow, Prefect, deployments) and browsers while the containers run.
- C: has about 24 GB free: Docker's data must live on D:.

## Run locally (optional; needs a restart for WSL)
1. Install WSL 2 (PowerShell as Administrator, then restart):
   `wsl --install --no-distribution`
2. Cap the Linux VM: copy `docker\wslconfig.example` to `%USERPROFILE%\.wslconfig`, then `wsl --shutdown`.
3. Install Docker Desktop (personal use is free), choose the WSL 2 engine. In Docker Desktop: Settings > Resources > Advanced, set **Disk image location** to a folder on D: (for example `D:\docker`). If your version does not show the setting, tell me before pulling any image.
4. In the project folder:
   ```powershell
   python -m src.serving.run --export-bundle
   docker compose up --build -d
   docker compose ps
   ```
   The first build downloads about 2-3 GB. API: http://localhost:8000/docs   Dashboard: http://localhost:8501
5. Stop: `docker compose down`. Free the space later: `docker system prune -af` (removes unused images).

## Where it is built and tested without your laptop
The images are built and smoke-tested on a GitHub Actions runner in Phase 14 (CI/CD), which has Docker and plenty of memory. Running them locally is optional.

## Troubleshooting
- `docker compose ps` shows the api as `starting` for up to two minutes: it loads and warms the model.
- "export the bundle first": run `python -m src.serving.run --export-bundle` (the registry must hold a production model).
- Out of memory (containers restart): raise `memory=` in `.wslconfig` only if you closed other programs; otherwise lower `max_batch_files`.
- The dashboard cannot reach the API: it uses `http://api:8000` inside compose. Outside compose, set `ROAD_SIGN_API_URL`.

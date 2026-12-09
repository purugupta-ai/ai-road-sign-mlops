# Phase 14 - CI/CD and the final end-to-end check

## What runs on GitHub (nothing on your laptop)
| Workflow | When | What it does |
|---|---|---|
| **CI** (`.github/workflows/ci.yml`) | every push to `main`, every pull request | installs the project on a clean Linux machine (CPU PyTorch), checks the syntax, runs the whole test suite; a second job scans the code *and its history* for passwords and API keys |
| **Docker** (`.github/workflows/docker.yml`) | pushes to `main`, pull requests that touch Docker files, tags `v*` | checks the compose file, Prometheus rules and Alertmanager settings; builds the API and dashboard images and starts each one as a smoke test; **a tag like `v1.0.0` also publishes both images** to GitHub's container registry (`ghcr.io/<you>/<repo>/api` and `/dashboard`) |
| **Dependabot** (`.github/dependabot.yml`) | weekly | opens pull requests that update the GitHub Actions and the Docker base images; nothing changes until you merge them |

The clean machine has **no data, no model files and no keys**. That is on purpose: it proves the project can be rebuilt from the repository alone. The images contain only code; the model bundle stays on your laptop (`runs/serving_cache`) and is mounted into the API container.

## Install
```powershell
cd D:\AI_Road_Sign_MLOps_Fresh
.\.venv\Scripts\Activate.ps1
Expand-Archive -Path "$env:USERPROFILE\Downloads\phase14_cicd.zip" -DestinationPath . -Force
python -m pytest -q tests/test_cicd.py tests/test_e2e_check.py tests/test_dashboard.py tests/test_docker.py
git add .
git commit -m "Phase 14: GitHub Actions (CI, Docker build and smoke test, secret scan), start/stop scripts, end-to-end check"
git push
```
Open `https://github.com/<you>/ai-road-sign-mlops/actions`. A yellow dot means running, a green tick passed, a red cross failed (click it, then the red step, to read why). The first run takes 10 to 20 minutes because it downloads PyTorch; later runs reuse a cache.

## Publish the images (a release)
```powershell
git tag v1.0.0
git push origin v1.0.0
```
When the Docker workflow turns green the images are under your repository's **Packages**. Pull one with `docker pull ghcr.io/<you>/ai-road-sign-mlops/api:v1.0.0`.

## Start, stop, check (on your laptop)
```powershell
.\scripts\start_all.ps1            # starts everything, waits until healthy, opens all the pages
python scripts\e2e_check.py        # one line per part: PASS, FAIL or SKIP
.\scripts\stop_all.ps1             # stop (data kept); add -Down to remove the containers too
```
`e2e_check.py` sends test pictures through the production and challenger models (one picture as JSON, one as an annotated image, and a batch of two), reads the MLflow registry aliases, asks Prometheus whether it collects from the API, whether the alert rules are loaded, whether Grafana, Alertmanager, Prefect and the dashboard are healthy, and whether the monitoring result reached the Pushgateway. A stopped group is shown as SKIP, or FAIL with `--require-all`.

## The pipeline worker (Prefect Run buttons and schedules)
The Prefect in Docker is the control board (history, Run buttons, approvals). The program that does the work when a button is pressed, and that
carries the weekly data check and the daily monitoring check, runs **on the laptop** because the flows need your Kaggle key, the data and the MLflow store.
`start_all.ps1` starts it in the background (no window) once Prefect answers; `stop_all.ps1` stops it.
```powershell
python -m src.orchestration.worker status      # running or not
python -m src.orchestration.worker start       # start it by hand (does nothing if it already runs)
python -m src.orchestration.worker stop
```
Its output is in `logs\deployments.out.log` and `logs\deployments.err.log`. Schedules only run while the laptop is on and the worker is running.
Do not run the old laptop Prefect (`python -m src.orchestration.dashboards`) at the same time: it uses the same port 4200.

### Start everything by itself at sign-in (optional)
```powershell
.\scripts\install_autostart.ps1        # one minute after you sign in: Docker stack + worker (also turn on "Start Docker Desktop when you sign in")
.\scripts\uninstall_autostart.ps1      # switch it off again
```

## After a promotion: deploy, roll back, back up
**Automatic deployment.** When the registry step changes which version serves (production or challenger), it now continues by itself:
1. a dated copy of the MLflow database (a backup that exists before anything changes),
2. the model bundle is exported (`python -m src.serving.run --export-bundle`, in its own process),
3. the MLflow copy that Docker shows is refreshed (`python -m src.tracking.docker_store`),
4. the running API is told to reload (`POST /reload`) and asked which versions it serves; they must match the registry.
The result is a table in `artifacts\reports\deploy_<time>.md` and in Prefect under Artifacts. A failing step never undoes the promotion; the previous model keeps serving until it is fixed. If the API is not running the last step is skipped (it reads the bundle when it starts). If the API needs a key, set `ROAD_SIGN_API_KEY` in the environment of the pipeline worker. Settings and the off switch: `configs\deploy_config.yaml`.

**Rollback (one command).**
```powershell
python -m src.registry.rollback --list                         # every version and which alias it holds
python -m src.registry.rollback --model arch1 --to 1           # shows the plan only
python -m src.registry.rollback --model arch1 --to 1 --yes     # moves the alias, then deploys it
```
Every rollback is recorded in `artifacts\registry\rollbacks.jsonl`. `--no-deploy` moves the alias only.

**Backup.** `configs\backup_config.yaml` names the destination (set to a folder on `E:`) and what to copy: the MLflow database (dated copies, the last 10 kept), `mlruns`, the model bundle, the reports and the settings. Only new or changed files are copied and nothing is deleted from the backup. It finishes with `dvc push` (the data).
```powershell
.\scripts\backup.ps1            # run it after every training or promotion, and before a demo
.\scripts\backup.ps1 -Status    # when was the last one
```
Restore (everything stopped): copy a `databases\mlflow_<time>.db` over `mlflow\mlflow.db`, copy `files\mlruns` back to `mlruns`, then `dvc pull`.

**Weekly backup by itself.** `.\scripts\schedule_backup.ps1` creates a Windows scheduled task (Sunday 20:00; runs at the next start if the laptop was off). Switch off with `-Remove`. The `E:` drive must be connected then.

**Both models at start.** Off by default (the 3 GB Docker VM is tight; a load once failed with 'Cannot allocate memory'). With `preload: ["challenger"]` in `configs/serving_docker.yaml` the API loads production, becomes ready, then loads the challenger in the background. Compare is fast straight after a restart. Cost: about 0.4 GB more in the API container (limit 2 GB; the whole stack then needs about 2.2 GB of the 3 GB given to Docker). Check with `docker stats`; if memory is short set `preload: []` and run `docker compose up -d api`.

**Recording the data state in DVC.** When `dvc status` shows only description files changed (check with `dvc diff`; the split must still read 695 / 153 / 153), record it without re-running anything: `dvc commit -f`, then `dvc push`, then `git add dvc.lock` and commit.

## Things to know
- The secret scan reads the whole history. If it flags something that is not a secret (a sample string in a test, say), open the failed step; it names the file and commit. Tell me before changing anything.
- Pull requests from other people never get access to your secrets; this project uses none (the Kaggle and Roboflow keys stay in your local `.env`). Training on Kaggle and the daily monitoring check run from your laptop through Prefect, not from GitHub.
- The CI machine cannot run the heavy parts (training, the 153-picture reference); those are covered by the unit tests with small fake data.

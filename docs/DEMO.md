# Demonstration guide (about 25 minutes)

## 30 minutes before
1. Plug the laptop in. Close the browser tabs, Teams, Zoom and anything else heavy: the stack needs about 2 GB of the 8 GB.
2. Open **Docker Desktop** and wait for the green "Engine running".
3. In PowerShell:
   ```powershell
   cd D:\AI_Road_Sign_MLOps_Fresh
   .\scripts\start_all.ps1
   ```
   It starts all 8 services and the pipeline worker, waits until they are healthy (2 to 6 minutes) and opens every page in the browser.
4. Check everything and warm up the models (the first run takes about 2 minutes):
   ```powershell
   python scripts\e2e_check.py
   ```
   You want **25 passed, 0 failed**.
5. Put 8 to 10 test pictures in one folder on the desktop: a clear sign, several signs in one picture, a far-away sign, a dark picture, a non-sign photo.
6. Optional: `python -m src.monitoring.run` for a fresh monitoring result, and `.\scripts\backup.ps1` so the backup is current.
7. **Rehearse the approval screen once** (part 4 below), so you have seen it work on this laptop.
8. Have the GitHub repository open: https://github.com/purugupta-ai/ai-road-sign-mlops

The demo does not need Docker Hub. It needs internet only for the GitHub pages; keep screenshots of them as a backup.

## The walk-through
**1. The idea (2 min).** README on GitHub: the diagram, the two architectures, "positive = Non-Reflective", and the note that this estimates visible appearance, not physical retroreflectivity.

**2. CI/CD (3 min).** GitHub > Actions: green CI and Docker runs; the secret scan; tags `phase-3-complete` to `v1.1.0`; **Packages** shows the published API and dashboard images. Say: every push runs about 400 tests on a clean machine, and a version tag publishes the images.

**3. Experiments and registry (3 min).** MLflow http://localhost:5000: the experiments and runs of both architectures (3 seeds each), metrics, a run's artifacts; **Models**: `road-sign-arch1-yolo26s` v1 = production, `road-sign-arch2-two-stage` v1 = challenger. Say: a new model replaces production only after a person approves it and it beats the current one on validation F1 by a margin; after a promotion the bundle is exported and the API reloaded by itself, and `python -m src.registry.rollback --list` shows every version with a one-command way back.

**4. Orchestration with Prefect (4 min).** http://localhost:4200 > **Deployments**: seven deployments (full-pipeline, weekly-check, data, compare, tune-imgsz, monitoring-check, register); the weekly check and daily monitoring check are scheduled.
Live: open **monitoring-check** > **Run** > **Custom run**, set `start_retraining` to **false**, run. Open the run: its logs, the **Artifacts** tab (the drift report), and the **Paused** state with the approval form. Press **Resume**, type your name, leave `approve` unticked (reject) or tick it (with `start_retraining` false it only records the answer). Say: drift recommends retraining, a person decides.
Do **not** run `full-pipeline` in a demo: it trains on a Kaggle GPU and can queue for hours. Describe it instead.

**5. The dashboard (5 min).** http://localhost:8501
- **Detect**, one picture: boxes, labels, confidence; download the annotated image and the PDF report.
- **Detect**, batch: upload several pictures, show the limit message, the **Clear** button and the batch PDF.
- **Compare models**: the confidence slider, the two architectures side by side, the PDF.
- **Model information**, **Performance**, **Data limits**: say what is honest about the model (small test set, small signs).

**6. The prediction API (1 min).** http://localhost:8000/docs > `POST /predict` > Try it out with a picture. Mention `/health`, `/ready`, `/metrics`, the upload limits and the optional API key.

**7. Monitoring (3 min).** Dashboard > **Monitoring** (status, drifted features, history, decisions); **Grafana** http://localhost:3000 (`admin` / `admin`) > "Road-sign reflectivity: service and model"; **Prometheus** http://localhost:9090/targets and /rules; **Alertmanager** http://localhost:9094. Say: the drift warning comes from test pictures that differ from the validation set, and it is a recommendation, never an automatic retraining.

**8. One command, one check (2 min).** Docker Desktop > Containers (8 services in the `road-sign` group), then `docker compose ps`, then show `python scripts\e2e_check.py` finishing with 25 passed. Say: `start_all.ps1` starts everything, `stop_all.ps1` stops it.

**9. Honest limits (2 min).** Small or far signs are weaker; the 960 px experiment gave no clear gain; the validation set is small (153 pictures); schedules need the laptop on; the backup is a command you run (it is not scheduled). The planned next steps are in `docs/OPEN_ITEMS.md`.

## If something goes wrong
| What you see | What to do |
|---|---|
| A page does not load | `docker compose ps`; then `docker logs road-sign-<name>-1 --tail 30` |
| The API says "starting" | wait; it needs up to two minutes to load the models |
| **Compare** hangs for a minute | the challenger is loading for the first time; the e2e check normally warms it up |
| No Run buttons in Prefect | `python -m src.orchestration.worker start` |
| The worker says it is not running | `python -m src.orchestration.worker status`, then see `logs\deployments.err.log` |
| A container is stuck | `docker compose --profile monitoring --profile mlops up -d` recreates what is missing |
| Docker says it cannot download | nothing in the demo needs a download; do not pull anything |

## After the demo
```powershell
.\scripts\stop_all.ps1
```
Then quit Docker Desktop (tray icon > Quit) to give the memory back to Windows.

## Questions a mentor may ask
- **Is it fully automated?** Triggers, checks, builds, publishing, drift detection and alerts are automatic. Promotion of a model and retraining after drift wait for a person on purpose.
- **Why are two architectures kept?** The comparison decides which one serves; the other stays as challenger.
- **Why not train in Docker?** The laptop has no GPU; training runs on Kaggle through Prefect and the results return to MLflow.
- **How do you know the model is still good in production?** Drift monitoring on the model's outputs and picture properties; it cannot see true labels, so it detects change, not error. Labelled feedback pictures in `data/feedback/labelled` can trigger a retraining recommendation too.

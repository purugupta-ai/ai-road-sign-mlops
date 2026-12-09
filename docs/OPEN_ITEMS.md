# Open items (on hold since 8 December 2026)

Phases 0 to 14 are finished and released (`v1.0.0`, `v1.1.0`). These four items were left for later by choice; none of them is needed for the pipeline to work.

| # | Item | Why it matters | What to do | Where |
|---|---|---|---|---|
| 1 | **More training pictures of small and far-away signs** | the largest remaining weakness of the model; a 960 px input size was tried and gave no clear gain | collect and label more such pictures in Roboflow, then press **full-pipeline** in Prefect (or let the weekly check pick them up) | Roboflow project, `docs/phase7_runbook.md` |
| 2 | **Results table in the README** | the README describes the system but shows no numbers | copy the validation and test metrics of the production model and the challenger from the comparison report into a table | `artifacts/reports/comparison/`, `README.md` |
| 3 | **Load both models when the API starts** | the first use of the challenger after a restart takes about a minute (it was 70 s in the final check) | an option in `configs/serving_docker.yaml` to load all aliases at start; costs start-up time and about 300 MB of memory | `src/serving/engine.py`, `src/serving/app.py` |
| 4 | **React front end (optional)** | a custom interface instead of Streamlit | only if the Streamlit dashboard stops being enough | new `frontend/` folder, talks to the same API |

## Noticed in the final review (not part of the four above)
- **After a promotion the deployment is now automatic** (bundle export, Docker copy, API reload and a check of the served versions), with a one-command rollback (`python -m src.registry.rollback`) and a backup (`.\scripts\backup.ps1`). See `docs/phase14_runbook.md`.
- **Approval in Prefect (Docker):** the pause-and-approve screen of the monitoring check has been tested with unit tests but should be rehearsed once live before it is shown (`docs/DEMO.md`).
- **Prefect in Docker starts with an empty history.** Older runs stay in the laptop's own Prefect database.
- **The Pushgateway forgets the last monitoring result when it restarts.** Run `python -m src.monitoring.run` again, or wait for the daily check.
- **Schedules only run while the laptop is on and the pipeline worker is running** (`python -m src.orchestration.worker status`).
- **The drift warning is real:** the pictures used for testing differ from the validation set. It will settle when real traffic arrives, or after rebuilding the reference (`python -m src.monitoring.run --build-reference`).

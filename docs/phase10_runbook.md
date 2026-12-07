# Phase 10: prediction service (FastAPI)

Start it (after Phase 9 has registered a model):

    python -m pip install -r requirements-serve.txt
    python -m src.serving.run                        # http://127.0.0.1:8000, interactive documentation at /docs

The service asks the MLflow registry for the version that holds the alias `production` and downloads it once
into `runs/serving_cache`. It uses the operating confidence stored in that version's model card.

| call | purpose |
|---|---|
| `GET /health` | the process is alive |
| `GET /ready` | a model is loaded (503 otherwise) |
| `GET /model`, `GET /models` | serving version, scores, caveats; the aliases that can be asked for |
| `POST /predict` | upload `file`; JSON result; options `model=challenger`, `conf=0.4`, `draw=true` (adds the picture as base64 text, for programs) |
| `POST /predict/image` | the same upload, answered with the picture itself: every sign boxed and labelled (shows as an image in /docs) |
| `POST /reload` | read the registry again after a model was promoted |
| `GET /metrics` | Prometheus metrics (requests, latency, detections per class, confidence) |

Example (PowerShell, from the project folder):

    curl.exe -F "file=@sign.jpg" "http://127.0.0.1:8000/predict?draw=false"

Behaviour worth knowing:
- Every upload is made upright and its black bars are cut, exactly like the training pictures. Boxes are returned in the
  coordinates of the uploaded picture.
- Set the environment variable `ROAD_SIGN_API_KEY` to require the header `X-API-Key` on `/predict` and `/reload`.
- One line per prediction goes to `logs/predictions/predictions_YYYY-MM-DD.jsonl` (the picture itself is not stored unless
  `prediction_log.save_images` is true). Phase 13 monitoring reads these files.
- Architecture 2 reports signs that are too small to classify as `unclassified_small`; it never guesses a class for them.
- The service starts even when no model is registered; `/ready` then answers 503 with the reason.

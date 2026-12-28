# FareCheck API

Production-ready FastAPI inference and receipt auditing server for **FareCheck** — an intelligent NYC taxi fare prediction and receipt auditing backend.

> **Important Disclaimer:** Flagged receipts (`Review` or `High priority`) represent statistical anomalies relative to historical base fares and **require human verification**. They do **not** constitute confirmed fraud or overcharging.

---

## Architecture Overview

```text
FareCheck/
├── app/
│   ├── __init__.py
│   ├── main.py                    # FastAPI app factory, lifespan loader, middleware, error handlers
│   ├── config.py                  # Pydantic BaseSettings environment configuration
│   ├── schemas.py                 # Strict Pydantic request/response contracts
│   ├── dependencies.py            # Service DI, optional X-API-Key auth, safe CSV upload reader
│   ├── routes/
│   │   ├── health.py              # GET /, GET /health
│   │   ├── model.py               # GET /api/v1/model/info
│   │   ├── predict.py             # POST /api/v1/predict
│   │   ├── audit.py               # POST /api/v1/audit, /bulk, /priority, GET /reports/{id}
│   │   └── evaluate.py            # POST /api/v1/evaluate
│   ├── services/
│   │   ├── model_service.py       # Read-only pipeline.pkl loader & vectorized inference
│   │   ├── preprocessing.py       # Exact wrapper around fare_audit.prepare_trips
│   │   ├── audit_service.py       # Read-only FareAudit loader & reporting
│   │   └── evaluation_service.py  # Regression evaluation (raw & 25-feature CSVs)
│   └── utils/
│       ├── validators.py          # Timestamp, borough, numeric, and upload signature checks
│       ├── logger.py              # Structured JSON logging with request-ID propagation
│       ├── csv_safety.py          # CSV formula-injection neutralization & TTL temp report store
│       └── rate_limiter.py        # Sliding-window per-IP rate limiter
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_predictions.py
│   └── test_audit.py
├── pipeline.pkl                   # Primary pre-trained model (unchanged)
├── fare_audit.py                  # Existing auditing logic (unchanged)
├── fare.ipynb                     # Existing research notebook (unchanged)
├── cleaned_taxi_data.csv          # Preprocessed 25-feature dataset (unchanged)
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .env.example
├── render.yaml
└── README.md
```

### Design Principles

- **Zero retraining or recalibration at runtime:** `pipeline.pkl` is loaded read-only once during FastAPI lifespan startup. `fit()`, `fit_transform()`, and `GridSearchCV` are never invoked.
- **Exact parity with training preprocessing:** Single and batch requests reuse `fare_audit.prepare_trips`, preserving exact column order, datetime features, full-timestamp overnight duration calculation, and one-hot borough encoding.
- **No duplicate scaling/polynomial steps:** Scaling and degree-4 polynomial expansion of `['distance', 'duration']` live inside `pipeline.pkl`.
- **No billing leakage:** `fare`, `tip`, and `total` are never passed as prediction features. Changing the charged `fare` on `/api/v1/audit` never changes `predicted_fare`.
- **Graceful degradation:** Prediction and evaluation endpoints stay fully operational even when the calibrated auditing artifact (`audit_engine.pkl`) has not yet been exported. Audit endpoints return `HTTP 503` with export instructions.
- **Vectorized batch processing:** Bulk auditing, priority ranking, and evaluation execute a single `pipeline.predict()` call per eligible batch—no row loops.
- **Production hardening:** Structured JSON logs (no sensitive receipt data logged), `X-Request-ID`, execution timing headers, configurable CORS, configurable rate limiting, optional `X-API-Key` auth, strict pickle-upload blocking, automatic temp-file cleanup, and CSV formula-injection protection.

---

## Model Integration (`pipeline.pkl`)

| Property | Verified Value |
| --- | --- |
| Artifact | `pipeline.pkl` (primary model; legacy `.pkl` files are unused) |
| Pipeline Steps | `ColumnTransformer` -> `StandardScaler` -> `Ridge` |
| Polynomial Features | `PolynomialFeatures(degree=4, include_bias=False)` on `['distance', 'duration']` |
| Regressor | `Ridge(alpha=0.1)` |
| Input Feature Count | `25` |
| Transformed Feature Count | `37` |
| Billing Leakage | None (`fare`, `tip`, `total` excluded; `tolls` preserved) |
| Timestamp Convention | Timezone-free NYC local timestamps (`YYYY-MM-DD HH:MM:SS`) |
| Supported Pickup Boroughs | `Bronx`, `Brooklyn`, `Manhattan`, `Queens` *(no Staten Island pickups in training)* |
| Supported Dropoff Boroughs | `Bronx`, `Brooklyn`, `Manhattan`, `Queens`, `Staten Island` |
| Target Runtime Stack | Python `3.12`, `scikit-learn==1.10.0`, `numpy==2.5.5`, `pandas==3.1.2` |

Live performance metrics are never hardcoded; upload any labeled CSV (including `cleaned_taxi_data.csv` or a raw NYC taxi CSV) to `POST /api/v1/evaluate` to compute live metrics.

---

## Exporting the Calibrated Auditing Engine (`audit_engine.pkl`)

Currently, the calibrated `FareAudit` object (`engine`) in `fare.ipynb` (cell 80) exists only in memory and is **not saved on disk**. To keep prediction endpoints operational while avoiding silent recalibration at startup, auditing endpoints return `HTTP 503` until you export it once.

Run this snippet once at the bottom of `fare.ipynb` after cell 80:

```python
import pickle

with open("audit_engine.pkl", "wb") as f:
    pickle.dump(engine, f)

print("Saved audit_engine.pkl successfully.")
```

Then restart the server (or point `AUDIT_ENGINE_PATH` to the saved file path). The server loads `audit_engine.pkl` once at startup without recalibrating.

---

## Auditing Methodology

`FareAudit` (in [fare_audit.py](fare_audit.py)) calibrates distance-band error thresholds using out-of-fold chronological residuals from `TimeSeriesSplit(n_splits=5)`:

- **Distance bands:** `0–2 mi`, `2–5 mi`, `Over 5 mi`
- **Upper review gate (`Review`):** excess fare (`actual - predicted`) > 95th percentile residual for the band
- **High priority gate (`High priority`):** excess fare > 99th percentile residual for the band
- **Statuses preserved:**
  - `Normal` — within the upper review threshold
  - `Review` — exceeds the 95th percentile residual for its distance band
  - `High priority` — exceeds the 99th percentile residual for its distance band
  - `Check data` — missing/invalid input fields (e.g., negative distance, unknown/unsupported borough, non-positive duration, missing fare)
  - `Outside range` — numeric inputs outside the training min/max bounds (`distance`, `duration`, `passengers`, `tolls`) or unusable model estimate
- **Priority review queue:** ranks flagged receipts by tier (`High priority` before `Review`), then descending excess USD (`gap_usd`), then ascending `row_id`. Default review budget is `floor(1%)` of incoming receipts (`len(report) // 100`).

---

## Local Setup & Startup

### 1. Create an isolated virtual environment

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables (optional)

```bash
cp .env.example .env
```

### 4. Run the server locally

```bash
uvicorn app.main:app --reload
```

Interactive documentation:
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`
- **OpenAPI JSON:** `http://127.0.0.1:8000/openapi.json`

### 5. Run automated tests

```bash
pytest -v
```

---

## API Endpoints

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/` | Public | API name, version, status, docs URLs |
| `GET` | `/health` | Public | Health status, model availability, audit engine availability |
| `GET` | `/api/v1/model/info` | Optional API key | Verified loaded pipeline metadata |
| `POST` | `/api/v1/predict` | Optional API key | Predict base taxi fare for a single trip |
| `POST` | `/api/v1/audit` | Optional API key | Audit a single receipt (`503` if `audit_engine.pkl` missing) |
| `POST` | `/api/v1/audit/bulk` | Optional API key | Vectorized bulk CSV receipt audit (20,000+ rows supported) |
| `GET` | `/api/v1/audit/reports/{report_id}` | Optional API key | Download sanitized CSV report from bulk/priority run |
| `POST` | `/api/v1/audit/priority` | Optional API key | Generate ranked priority review queue (default 1% budget) |
| `POST` | `/api/v1/evaluate` | Optional API key | Evaluate loaded pipeline on labeled raw or 25-feature CSV |

---

## Example Requests & Responses

### `POST /api/v1/predict`

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "pickup": "2019-04-03 12:00:00",
    "dropoff": "2019-04-03 12:18:00",
    "distance": 3.0,
    "passengers": 1,
    "tolls": 0,
    "pickup_borough": "Manhattan",
    "dropoff_borough": "Manhattan"
  }'
```

Response:

```json
{
  "success": true,
  "data": {
    "predicted_fare": 14.09,
    "currency": "USD",
    "duration_seconds": 1080.0,
    "distance_miles": 3.0
  }
}
```

### `POST /api/v1/audit`

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/audit" \
  -H "Content-Type: application/json" \
  -d '{
    "receipt_id": "REC-1001",
    "pickup": "2019-04-03 12:00:00",
    "dropoff": "2019-04-03 12:18:00",
    "distance": 3.0,
    "passengers": 1,
    "tolls": 0,
    "pickup_borough": "Manhattan",
    "dropoff_borough": "Manhattan",
    "fare": 22.0
  }'
```

### `POST /api/v1/audit/bulk`

Returns summary JSON + `download_url` (or pass `?download=true` to stream the sanitized CSV directly):

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/audit/bulk" \
  -F "file=@receipts.csv;type=text/csv"

# Direct CSV download
curl -X POST "http://127.0.0.1:8000/api/v1/audit/bulk?download=true" \
  -F "file=@receipts.csv;type=text/csv" \
  -o audited_receipts.csv
```

### `POST /api/v1/audit/priority`

```bash
# Default budget: floor(1% of rows)
curl -X POST "http://127.0.0.1:8000/api/v1/audit/priority" \
  -F "file=@receipts.csv;type=text/csv"

# Custom integer budget or percentage
curl -X POST "http://127.0.0.1:8000/api/v1/audit/priority?budget=25" \
  -F "file=@receipts.csv;type=text/csv"

curl -X POST "http://127.0.0.1:8000/api/v1/audit/priority?budget_pct=0.02" \
  -F "file=@receipts.csv;type=text/csv"
```

### `POST /api/v1/evaluate`

Supports both raw NYC taxi CSVs (`pickup`, `dropoff`, `passengers`, `distance`, `tolls`, `pickup_borough`, `dropoff_borough`, `fare`) and the preprocessed 25-feature format (`cleaned_taxi_data.csv`):

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/evaluate" \
  -F "file=@cleaned_taxi_data.csv;type=text/csv"
```

### Postman Testing

1. Create a Postman collection with base URL `{{base_url}} = http://127.0.0.1:8000`.
2. If `API_KEY` is configured, add header `X-API-Key: {{api_key}}` at the collection level.
3. For JSON endpoints (`/api/v1/predict`, `/api/v1/audit`), select **Body → raw → JSON**.
4. For CSV endpoints (`/api/v1/audit/bulk`, `/api/v1/audit/priority`, `/api/v1/evaluate`), select **Body → form-data**, add key `file` with type **File**, and select your `.csv` file.

---

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `APP_NAME` | `FareCheck API` | Application display name |
| `APP_VERSION` | `1.0.0` | API version string |
| `ENVIRONMENT` | `production` | Runtime environment label |
| `HOST` | `0.0.0.0` | Bind host |
| `PORT` | `8000` | Bind port (auto-injected by Render/Railway) |
| `LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `MODEL_PATH` | `pipeline.pkl` | Path to fitted scikit-learn pipeline |
| `AUDIT_ENGINE_PATH` | `audit_engine.pkl` | Path to exported calibrated `FareAudit` pickle |
| `STRICT_SKLEARN_VERSION` | `false` | Fail startup if sklearn emits `InconsistentVersionWarning` |
| `ENFORCE_PREDICTION_BOUNDS` | `true` | Decline single predictions outside training range |
| `API_KEY` | *(empty)* | Optional secret key enabling `X-API-Key` auth on `/api/v1/*` |
| `CORS_ORIGINS` | `http://localhost:3000,...` | Comma-separated allowed CORS origins |
| `RATE_LIMIT_ENABLED` | `true` | Enable per-IP sliding-window rate limiting |
| `RATE_LIMIT_REQUESTS` | `120` | Max requests per IP per window |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Rate limit window duration in seconds |
| `MAX_UPLOAD_SIZE_MB` | `25` | Max CSV upload size in MB |
| `MAX_CSV_ROWS` | `50000` | Max rows allowed per CSV upload |
| `REPORT_TTL_SECONDS` | `900` | Retention TTL for generated downloadable CSV reports |
| `MAX_STORED_REPORTS` | `20` | Max concurrent temporary CSV reports retained on disk |

---

## Docker & Cloud Deployment

### Build and run locally with Docker

```bash
docker build -t farecheck-api:latest .
docker run -d --name farecheck-api -p 8000:8000 --env-file .env.example farecheck-api:latest
curl http://127.0.0.1:8000/health
```

To include an exported `audit_engine.pkl` without rebuilding the image:

```bash
docker run -d --name farecheck-api -p 8000:8000 \
  -v "$(pwd)/audit_engine.pkl:/app/audit_engine.pkl:ro" \
  farecheck-api:latest
```

### Deploy to Render

1. Push the repository to GitHub (after reviewing files).
2. In Render, choose **New → Blueprint** and connect the repository (`render.yaml` is pre-configured with Docker runtime and `/health` check).
3. Optionally set `API_KEY` and update `CORS_ORIGINS` in the Render dashboard.
4. Render injects `PORT` automatically; the container binds to `0.0.0.0:${PORT:-8000}`.

### Deploy to Railway

1. In Railway, create a new project from the GitHub repository.
2. Railway automatically detects the `Dockerfile`.
3. Configure environment variables (`CORS_ORIGINS`, optional `API_KEY`, etc.) and set healthcheck path to `/health`.
4. Railway injects `PORT` automatically.

---

## Model & Historical Dataset Limitations

- **Historical dataset window:** Trained on the Seaborn NYC taxi dataset (`mwaskom/seaborn-data/master/taxis.csv`), spanning **February 28 – March 31, 2019** (6,291 cleaned rows).
- **Tariff drift:** NYC taxi base rates, surcharges, and congestion pricing have changed since 2019. Predictions reflect 2019 metered base fares, not current tariffs.
- **Temporal features:** `pickup_year` and `dropoff_year` are constant (`2019`) in training data, so predictions should not be interpreted as capturing multi-year inflation or fare updates.
- **Geographic coverage:** `pickup_borough_Staten Island` was absent from the fitted pipeline, so Staten Island pickups are rejected rather than silently miscoded. Only 2 Staten Island dropoffs existed in the dataset.
- **Extrapolation risk:** Because the pipeline uses degree-4 polynomial features on `['distance', 'duration']`, inputs far outside the observed training domain (`distance` ~ 0–36.7 mi, `duration` ~ 3–6,460 s, `passengers` 1–6, `tolls` 0–24.02 USD) can explode. Both `/api/v1/predict` and `FareAudit` enforce strict range safeguards.
- **Base fare only:** Predicts and audits base metered `fare` (excluding `tip`, taxes, and surcharges). `tolls` is an input feature as required by `pipeline.pkl`.
- **Single-instance state:** In-memory rate limiting and temporary report storage are designed for single-instance/low-cost deployments. For horizontal multi-worker scaling, back rate limiting and report storage with Redis / object storage.

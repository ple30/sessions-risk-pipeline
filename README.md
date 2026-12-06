# Session Risk Pipeline

Trains a model to flag suspicious sessions and serves risk score for each session through a stream pipeline.

**Python 3.12. Prerequisites: `make`, `curl`, internet access. Nothing else needs to be installed — `make setup` fetches its own Python. On Windows, run inside a Linux environment such as WSL.**

---

## How to run

```bash
# 1. Clone the repository and enter the directory
git clone https://github.com/ple30/sessions-risk-pipeline.git
cd sessions-risk-pipeline

# 2. Create the virtualenv and install pinned dependencies 
make setup

# (Optional) Retrain from scratch — a trained model artifact is already committed
make train
```

There are two ways to run the pipeline. Both read `stream_sessions.csv` and produce the same output files.

---

**Option A — File worker** (`make stream`)

Scores sessions in a single process by reading the CSV directly. No server needed. Sufficient for this assignment only.

```bash
# from this project repo root
make stream
# → output/scored_sessions.csv   
# → output/rejected.jsonl        (unscoreable records with reason)
```

---

**Option B — HTTP service** (`make serve` + `make replay`)

A FastAPI service loads the model and exposes `POST /score`. A separate replay client reads the CSV and sends each record over HTTP. This is closer to how this would run in production when sessions arrive continuously as a stream instead of a CSV.

```bash
# Terminal 1 — from this project repo root, start the scoring service (stays running)
make serve

# Terminal 2 — from this project repo root, replay stream_sessions.csv through the service
make replay
# → output/scored_sessions.csv
# → output/rejected.jsonl
```

(Optional) Override the service URL with `SESSIONRISK_SERVICE_URL=http://host:port make replay`.

---

Expected output (similar for options A and B):

```
Replaying stream_sessions.csv 
  ... 1000 records processed
Done in Xs: read 4,430 | scored ok N | degraded N | rejected N
```

Output files written to `output/`:

- `scored_sessions.csv` — one row per scored session with columns: `session_id`, `risk_score`, `status`, `issues`
- `rejected.jsonl` — one JSON object per rejected record with fields: `line`, `reason`, `record`

Each scored record has one of three statuses:

- **ok** — clean record, all fields parsed successfully.
- **degraded** — record had at least one bad field (e.g missing values, truncated JSON payload). The bad field becomes `NaN` and is imputed with the training-set median before scoring. The record still gets a risk score, but the `issues` column in `scored_sessions.csv` lists what was wrong.
- **rejected** — record could not be scored at all (e.g. missing `session_id`, wrong number of columns, malformed CSV line). Written to `rejected.jsonl` with a reason. The stream continues.

---

## The model

### Feature engineering

| Raw column | What was extracted | Why |
|---|---|---|
| `event_ts` | UTC hour of day, day of week | The raw ISO 8601 string cannot be fed to a model directly. Date, month and year are excluded because they are largely consistent across the dataset and carry no known fraud signal |
| `sensor_payload` | n\_sensors, mean of sensor means, mean of sensor variances | Per-sensor features were initially included and then dropped after feature selection process. Found that aggregates carry more signals than per-sensor features. See `src/sessionrisk/features.py` for more details to verify this. |
| `granted_permissions` | Count of permissions | Rather than one-hot encoding individual permissions, only the count is used because inspection of the training data showed that the total number of permissions is what correlates with risk, not which specific permissions are held |
| `client_ua` | App major/minor/patch version | OS family and `app_build_channel` are already captured by other columns. Only useful information left is the app version. Outdated versions can contribute to compromised sessions |

**Feature selection** was a two-step process:

1. **Univariate PR-AUC screening**: each candidate feature was scored individually against the label. Features with univariate PR-AUC close to the 0.042 random baseline were flagged for removal. This flagged per-sensor means and variances, the three categorical columns, and `hour_of_day` / `noise_*`.
2. **Wald tests, likelihood-ratio tests (LRT), and permutation importance**: Wald tests and LRT after fitting Logistic Regression and permutation importance from HGBC confirmed the flagged features are non-significant and were dropped.

Run `make train` to see the final test results for the retained features.

**Note on interaction effects.** Both univariate screening and Wald tests assess features in isolation or under a linear model. A feature that appears weak on its own may carry signal in combination with another (e.g. a `retry_count × handshake_ms` product term). Tree model (HGBC) handles interactions but the permutation importance may not fully reflect which interactions generalise. This is a known gap in the feature selection process.

### Evaluation

Two metrics are reported:

- **PR-AUC**: summary of the precision–recall tradeoff. With 4.2% positives, accuracy and ROC-AUC are dominated by the majority class; PR-AUC measures how well the model ranks the actual positives regardless of where the threshold is set.
- **Precision @ 80% recall (P@R80)**: the precision achieved when the threshold is set low enough to catch 80% of suspicious sessions. Directly answers the business question: "of every 10 sessions we flag, how many are actually suspicious?" 

Validation scheme: **StratifiedGroupKFold(5) by `account_id`**. Splitting by account prevents the same account appearing in both train and validation folds, which mirrors the streaming scenario as `stream_sessions.csv` contains different accounts from the training set.

| Model | CV PR-AUC (mean ± std) | CV P@R80 (mean ± std) | Random baseline |
|---|---|---|---|
| Logistic Regression | **0.904 ± 0.034** | **P@R80 0.876 ± 0.065** | 0.042 |
| HistGradientBoosting | 0.822 ± 0.061 | 0.747 ± 0.113 | 0.042 |

Logistic Regression is simpler and outperforms the ensemble and has lower variance across folds, this is likely because the signal is predominantly linear given the engineered features. The final model is LR trained on the full training set.

### Expected performance on unseen data

CV PR-AUC of **0.904 ± 0.034** on validation folds. Because validation folds contain entirely unseen accounts, this estimate already reflects the same condition as the stream so we expect similar performance. The low std suggests the estimate is stable across folds.

Overfitting is checked by comparing training and validation PR-AUC within each fold (`make train` prints both). The gaps across the 5 folds for LR were: **+0.011, +0.069, +0.040, +0.055, -0.048**. All are small which indicates no expected overfitting on the stream as L1 regularisation is doing its job.


### Least confident about

- **`client_ua` parser** The regex was written to cover three observed formats in the training data. If there is a new format in the stream that does not match this, we cannot get the app version. Since app version is a significant feature (based on Wald test), missing it degrades predictive power.
- **NaN imputation using the training-set median.** When a field is missing or invalid at inference time, it is replaced with the median computed during training. When the stream population differs from training, this imputed value could be systematically wrong.

- **HTTP service throughput** The FastAPI service scores one record per request synchronously. This is sufficient for the current volume but would become a bottleneck at higher throughput. Alternatively, we can use Kafka in such cases.
- **`hour_of_day` column in the raw data.** The dataset contains a pre-computed `hour_of_day` column that does not match `utc_hour_of_day` derived from `event_ts`. Inspection shows the gap between the two is neither consistent within accounts nor correlated with any fixed timezone offset. It was excluded alongside `noise_*` after feature selection found no signal.
- **`noise_a`, `noise_b`, `noise_c` columns.** These columns appear in the data with no documentation. They were excluded from the model after feature selection showed no signal, but their meaning is unknown.
---

## The pipeline

### Architecture

```
stream_sessions.csv
        │
        ▼
  iter_records()          ← yields one dict per row; CSV errors yielded, not raised
        │
        ├─ bad CSV line ──────────────────────────► rejected.jsonl
        │
        ▼
  score_record()
        │
        ├─ missing session_id / column count wrong ► rejected.jsonl
        │
        ├─ bad field value ──► NaN feature, status = "degraded"
        │                                           ┐
        ▼                                           │
  model.predict_proba()                             │
        │                                           │
        ▼                                           │
  scored_sessions.csv ◄───────────────────────────-┘
```

Single-process file worker (`make stream`). Alternatively, an HTTP service (`make serve`) exposes `POST /score` so the stream can be replayed (`make replay`) through it from a separate process or machine.

### Design rationale

A file-based approach was chosen because it is sufficient for this assignment where the stream is in a CSV and the volume (4,430 records) fits comfortably in a single process. The HTTP path (`app.py` + `replay.py`) is included as a closer analogue to a production deployment.

**Trade-offs:** no persistent queue, no consumer-group semantics, no horizontal scaling, no backpressure. If the service (`make stream` or `make serve`) crash halfway through, replay must start from the beginning.

**At 100x volume or in production:** a Kafka topic per session source, with a consumer group running `score_record` workers and committing offsets only after a successful write. The scoring service is stateless (model loaded once at startup) and scales horizontally behind a load balancer.

### Model artifact

`models/model.joblib` and `models/model_meta.json` are committed to the repository. `make stream` loads them at startup and validates that the feature list in `model_meta.json` matches the feature list in `features.py`, if not trigger exits immediately.

### Failure behaviour

| Failure | Behaviour |
|---|---|
| Malformed CSV line | Written to `rejected.jsonl` with reason; stream continues |
| Missing `session_id` | Rejected; stream continues |
| Bad field value (text for number, truncated JSON) | NaN feature; record scored and flagged `degraded` |
| Model file missing or corrupt | Fatal exit at startup (exit 2) with hint to run `make train` |
| Feature list mismatch (model vs code) | Fatal exit at startup, should rerun `make train`|
| Unexpected exception during scoring | Rejected with error details; stream continues |

### Before this runs in production


- **Fixed training data.** The model is trained on a fixed training dataset. If the population of sessions shifts over time (new device types, new OS versions), model performance degrades. In production, the score distribution and feature distributions should be monitored over time, and a retraining trigger should be put in place when drift is detected.

- **Replace file replay with a real queue.** The current pipeline reads a static CSV. In production, sessions arrive continuously and need to be published to a durable queue (e.g. Kafka) so records are not lost if the scorer is temporarily down, and so multiple workers can consume in parallel.

- **Model versioning and hot-reload.** The model artifact is currently loaded once at startup and baked into the deployment. In production, models are retrained periodically as new labelled data arrives. The service needs a way to load a new model version without downtime.

- **Observability.** There is currently no instrumentation. At minimum, production needs: throughput (records/sec), rejection rate, degraded rate, score distribution over time, and latency per record. These should be monitored with alerts, for example a sudden spike in rejection rate likely means an upstream data format change.

- **More tests.** Currently only have unit tests to cover feature engineering and stream fault tolerance. Production CI/CD pipeline would need more tests such as integration tests.

---

## (Optional) Tests

```bash
make test
```

Runs 10 unit tests across two files:

- **`tests/test_features.py`** — verifies feature engineering: good records produce the correct features; bad fields degrade to NaN with the right issue flags; all three UA string formats parse to the same version; the batch path produces the same result as the per-row path.
- **`tests/test_stream.py`** — verifies that bad records (missing session ID, truncated JSON, text-for-number, malformed CSV lines) do not stop the stream and are correctly classified as `degraded` or `rejected`.

---

## (Optional) Cleanup

```bash
# Remove output files and Python caches (keeps the virtualenv)
make clean

# Remove everything including the virtualenv (re-run `make setup` to restore)
make distclean
```

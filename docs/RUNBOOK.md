# OmniOCR Operator Runbook

## Installation

```bash
pip install -e ".[pdf,kraken,opencv,docx,dev]"
```

### For cloud/server:

```bash
pip install -e ".[cloud]"   # or .[server]
```

## Starting

### Desktop (Streamlit review UI)

```bash
streamlit run editions/desktop/review_ui.py
```
URL: http://localhost:8501

### Server (FastAPI + RQ)

```bash
uvicorn editions.server.main:app --host 0.0.0.0 --port 8000
rq worker --url redis://localhost:6379 omniocr
```
API: http://localhost:8000

### Cloud (FastAPI + Celery + Redis)

```bash
docker compose -f editions/cloud/docker-compose.yml up
uvicorn editions.cloud.main:app --host 0.0.0.0 --port 8000
celery -A editions.cloud.celery_app worker --loglevel=info
```
API: http://localhost:8000/docs

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `OMNIOCR_MAX_UPLOAD_BYTES` | 2 GB | Max upload size |
| `OMNIOCR_ENABLE_VLM` | `false` | Desktop review UI only. Let a vision model read pages with doubtful lines (suggestions only). Whole page images are sent to it. Server and cloud ignore it and log a warning; the CLI uses `--unlimited-ocr-url` instead |
| `OMNIOCR_UNLIMITED_OCR_URL` | — | Desktop review UI only. OpenAI-compatible endpoint serving Unlimited-OCR-2; asked first |
| `OMNIOCR_VLM_API_KEY` | — | Desktop review UI and `omniocr run --proofread`. OpenRouter API key. In the UI that model is asked when it is the only one set, or when Unlimited-OCR fails |
| `OMNIOCR_VLM_API_URL` | OpenRouter | Desktop review UI and `--proofread`. OpenAI-compatible address that gets the page images instead of OpenRouter. `--proofread` then needs no key |
| `OMNIOCR_PROOFREAD_MODELS` | — | CLI and desktop review UI. The two models of `omniocr run --proofread`: `A,B`, or `A,A` for one model reading twice. Setting it sends nothing; the flag does. The review UI shows the stored answers of these models, and leaves out its cloud page reader |
| `OMNIOCR_TESSERACT_LANGUAGE` | `grc+ell+eng` | Server, cloud and desktop review UI. Tesseract language packs. The CLI uses `--lang` instead |
| `OMNIOCR_KRAKEN_MODEL_PATH` | manifest default | Server, cloud and desktop review UI. Path of the Kraken `.mlmodel`. The CLI uses `--model` instead |
| `OMNIOCR_REVIEWER` | the OS user | Desktop review UI. The name stored with each correction; set it on a shared account |
| `OMNIOCR_API_KEYS` | — | Server and cloud. `key:tenant,key:tenant`. Without it every request is refused |
| `OMNIOCR_ALLOWED_HOSTS` | `localhost,127.0.0.1` | Server and cloud. The `Host` names that the API answers to |
| `OMNIOCR_CORS_ORIGINS` | — | Server and cloud. Web origins that may call the API from a browser |
| `OMNIOCR_UPLOAD_DIR`, `OMNIOCR_RESULT_DIR` | `uploads`, `results` | Server and cloud. The API and the worker must see the same folders |
| `OMNIOCR_APP_NAME` | `"omniocr"` | App identifier for logs |
| `OMNIOCR_MAX_WORKERS` | `1` | Pages a server or cloud worker recognizes at once (1 = one after another). The CLI uses `--workers` instead |
| `OMNIOCR_JOB_TIMEOUT_S` | `21600` (6 h) | Server and cloud. Longest run of one job. No new page starts in its last minute (last 10% of a limit under 10 minutes), and the job fails with "the job reached its time limit" |
| `OMNIOCR_RESULT_TTL_S` | `604800` (7 days) | Server and cloud. How long a result is kept. Expired files are deleted when the next job starts |
| `OMNIOCR_UPLOAD_TTL_S` | `604800` (7 days) | Server and cloud. When an upload that a killed worker left is deleted, also as the next job starts. Keep it above the longest time a job waits in the queue: a job whose upload is gone fails |
| `OMNIOCR_DROP_RUNNING_HEADS` | `true` | Server and cloud. Leave running heads and page numbers out of the result. The job status counts them in `running_heads_dropped`; `false` keeps them |
| `OMNIOCR_REDIS_URL` | `redis://localhost:6379/0` | Redis URL for the Cloud broker |

## Performance Tuning

### Parallel page processing

Set `max_workers` when constructing the pipeline to enable ThreadPoolExecutor-based
parallelism. Each page is processed in a separate thread; results are assembled in
page-number order:

```python
pipeline = PipelineOrchestrator(max_workers=4, ...)
result = pipeline.run(pdf_bytes)
```

Start with `max_workers=2` and scale up to the number of CPU cores. The default
(`None`) preserves the original synchronous, single-threaded behavior.

The server and cloud editions build the pipeline for you: set `OMNIOCR_MAX_WORKERS` on the
worker (the compose files pass it through, default 1). Every page in flight holds its image and
runs the engines, so memory and CPU grow with it. Measured on 7 corpus pages on a 24-thread
CPU: 52 s at 1 worker, 33 s at 4, with byte-identical text. Check `omniocr_page_duration_seconds`
and the container's memory before raising it on a long book.

### TTL cache eviction

Wrap engines with `CachingEngine(engine, ttl=3600)` to prevent cross-document cache
leakage in long-running worker processes. Entries expire after `ttl` seconds:

```python
from omniocr.infrastructure.resilience import CachingEngine
cached = CachingEngine(my_engine, max_size=128, ttl=3600)
```

## Common Issues

| Symptom | Likely Cause | Fix |
|---|---|---|
| `No module named 'kraken'` | Kraken not installed | `pip install -e ".[kraken]"` |
| `Image is not bi-level` | Wrong PIL mode | Fixed in code — reinstall if using old version |
| `Kraken layout segmentation failed` | Kraken not installed | `pip install -e ".[kraken]"` |
| Upload > 200 MB | Streamlit default limit | Already configured for 2 GB — check `.streamlit/config.toml` |
| `VLM extraction failed` with `HTTP Error 401` | Missing or invalid API key | Check `OMNIOCR_VLM_API_KEY` |
| `VLM extraction failed` with `the answer was cut off` | The page is too long for one answer | Nothing to repair: the engines' text stays, and the doubtful lines are flagged `vlm_unavailable` |
| `omniocr eval` exits with 2 and `not checked, no entry in …` | The baseline file has no entry for that script | Add one entry for each script, not for each page (README, "Measure an engine") |
| Searchable PDF fails | No font with Greek letters found | Install Arial, Liberation Sans or DejaVu Sans; the exporter looks for these in the usual system folders |

## Monitoring

- Pipeline logs: `structlog` with `pipeline_start`, `page_completed`, `page_failed`
- VLM: no per-request logging yet — use network proxy
- Problems on a page: `page_failed`, `engine_failed`, `text_outside_lines`, `page_reader_failed`
- Result of a run: `omniocr run --json` lists `failures`, `empty_pages` and `warnings`; the server and
  cloud job status has its own counts
- Coverage: `python -m pytest --cov=packages/omniocr`

### Metrics (server and cloud)

`GET /metrics` on the API serves Prometheus text. It needs a valid API key, so scrape with a
bearer token (`authorization: {type: Bearer, credentials: <key>}`), and the scraper's `Host`
must be in `OMNIOCR_ALLOWED_HOSTS`. There are no tenant labels.

| Metric | Written by | Labels |
|---|---|---|
| `omniocr_http_requests_total` | API | `method`, `route` (template, never the URL), `status` |
| `omniocr_jobs_submitted_total` | API | none |
| `omniocr_pages_total` | worker | `outcome` = `completed` or `failed` |
| `omniocr_page_duration_seconds` | worker | histogram |
| `omniocr_page_failures_total` | worker | `error_type` (for example `EmptyPage`) |
| `omniocr_jobs_total` | worker | `outcome` = `done` or `failed` |
| `omniocr_job_duration_seconds` | worker | histogram |

The API and the workers are separate containers. The compose files mount one volume
(`omniocr-metrics`) at `/metrics` in both and set `PROMETHEUS_MULTIPROC_DIR=/metrics`; every
process writes its counters there and a scrape adds them up. Without that variable, `/metrics`
shows only the API's own numbers. Counts survive restarts because the files stay on the volume;
`docker compose down -v` resets them. Each worker process leaves a small file set behind, and an
RQ work horse is one process per job, so the directory grows with the number of jobs.

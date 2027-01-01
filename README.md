<h1 align="center">OmniOCR</h1>

<p align="center">
  <strong>Printed Greek OCR — Modern, polytonic, Ancient, Byzantine, Pontian</strong><br>
  Faithful (diplomatic) transcription for scholarly, liturgical, and historical texts.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-blue" alt="Python 3.11 / 3.12">
  <img src="https://img.shields.io/badge/typing-mypy%20--strict-blue" alt="mypy --strict">
  <img src="https://img.shields.io/badge/coverage-%E2%89%A580%25%20CI--enforced-brightgreen" alt="Coverage gate 80%">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
</p>

---

OmniOCR converts scanned Greek print into editable, searchable text. It targets the
varieties general-purpose OCR handles worst — polytonic orthography, critical editions
with apparatus, Byzantine typefaces and ligatures — and exports to DOCX, Markdown,
searchable PDF, TXT, ALTO-XML, and PAGE-XML.

It runs **CPU-only** by default, uses a GPU automatically when one is present, and is
built around one non-negotiable rule.

### Faithfulness over fluency

For scholarly Greek a plausible reading is worse than a flagged uncertain one. No stage
of the pipeline silently alters recognized text.

- **Box-grounded engines** (Tesseract, Kraken) are the source of truth. Every character
  is auditable back to a region of the page image.
- **Post-correction suggests, never rewrites.** Lexicons, diacritic validation, and
  hyphen joins emit `Suggestion` objects with a reason. A human accepts or rejects.
- **VLM output is opt-in** and never exported. It is asked only about pages where the engines
  disagree or read nothing; its reading of a line is a suggestion, and one far from what every
  engine read is withheld and flagged.
- **Archival exports are verbatim.** ALTO and PAGE-XML always carry the raw recognized
  lines, whatever the rendering exports do. Only a character that XML does not allow is
  written as U+FFFD, with a warning that gives the number.

---

## Install

Requires Python 3.11+ and [Tesseract](https://github.com/tesseract-ocr/tesseract) on
`PATH` with the `grc` and `ell` language packs. The committed accuracy baselines
were measured with the [`tessdata_fast`](https://github.com/tesseract-ocr/tessdata_fast)
packs; `tessdata` and `tessdata_best` give different numbers and fail
`tests/test_engine_accuracy.py`.

```bash
pip install -e ".[tesseract,pdf,kraken,opencv,docx,dev]"
# plus the review UI:   pip install -e ".[desktop]"
```

The core package has **zero required dependencies** — every engine and format is an
extra, so a minimal install stays small.

| Extra | Enables |
|---|---|
| `pdf` | PDF page rendering and streaming ingest (PyMuPDF) |
| `tesseract` | Tesseract recognition and word boxes |
| `kraken` | Kraken segmentation and recognition — the accuracy driver |
| `opencv` | Preprocessing: grayscale, despeckle, and the binarizations of `--variants` |
| `docx` | DOCX export |
| `vlm` | Vision-language second opinion (stdlib only, no new deps) |
| `calamari` | Calamari extra voter (`--calamari-model`) — **GPLv3**, subprocess-isolated |
| `training` | Kraken fine-tuning with MLflow tracking |
| `desktop` | The Streamlit review UI |
| `server` / `cloud` | Server and Cloud edition runtimes |
| `dev` | pytest, ruff, mypy, bandit, pip-audit |

### GPU, and the torch/torchvision trap

The `kraken` extra pulls in **torch** and **torchvision**, and the two must
come from the *same* wheel index. Installing one alone is the most common way
to break this project:

```bash
# WRONG — reinstalls torch only, strands torchvision on a different ABI
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu124
```

Each CUDA index carries its own version ceiling — cu124 tops out at torch 2.6 /
torchvision 0.21 — so that command can silently *downgrade* torch and leave a
torchvision built for a newer one. Kraken then fails on every page with
`operator torchvision::nms does not exist`, which names neither the cause nor
the fix. Install all of them together instead:

```bash
# CPU (default, always works)
pip install --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# CUDA — pick ONE index and pin all three to it
pip install --force-reinstall torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

A GPU is never required. It is used automatically when present and is worth
having: Kraken recognition is the pipeline's bottleneck at roughly 60–90 s per
page on CPU. Check your card's compute capability is in `torch.cuda.get_arch_list()`
before assuming a CUDA build supports it — recent builds have dropped older
architectures.

Verify the environment before committing to a long run:

```bash
omniocr doctor
```

`doctor` reports the torch/torchvision pairing and exits non-zero if it is
broken, so this class of failure surfaces in a second rather than an hour in.

`doctor` exits `3` and names the missing engine, language pack, or model.

---

## Quick start

```bash
omniocr run book.pdf --out book.docx --engine ensemble --script polytonic --structure
```

Without `--out`, output lands in `Outputs/<input-name>.txt`. Format is inferred from the
extension and can be forced with `--format`.

Always smoke-test the engine/script/language combination before a full book:

```bash
omniocr run book.pdf --max-pages 5 --json
```

### CLI reference

| Flag | Default | Purpose |
|---|---|---|
| `--engine` | `ensemble` | `tesseract` (fast) · `kraken` · `ensemble` (`kraken` and `ensemble` build the same Kraken + Tesseract pipeline) |
| `--script` | `polytonic` | `modern` `polytonic` `ancient` `byzantine` `pontian` `mixed` `unknown` |
| `--format` | from `--out` | `txt` `md` `docx` `pdf` `alto` `page`. `page` writes an XML file for one page, and a ZIP archive with one file for each page for several |
| `--lang` | `grc+ell+eng` | Tesseract language pack |
| `--model` | manifest default | Kraken `.mlmodel` path |
| `--model-select` | `default` | `default` trusts `models/manifest.json`; `bakeoff` probes every bundled model on the first page and keeps the best. Ignored with `--model` |
| `--variants N` | `1` | `1`, `3` or `4`. Recognize each page from N differently binarized images and offer the word-level merge for review; each variant multiplies recognition time |
| `--no-text-layer` | off | Recognize every PDF page, even where it has a usable embedded text layer |
| `--structure` | off | Reconstruct paragraphs, join hyphens, mark running heads |
| `--keep-running-heads` | off | Export running heads and page numbers too. By default they are left out, and the run says how many. A head is recognized because it repeats on nearby pages |
| `--drop-running-heads` | off | Kept for older scripts: leaving them out is the default now. Implies `--structure` |
| `--workers N` | `1` | Process N pages concurrently |
| `--max-pages N` | all | Stop after N pages |
| `--json` | off | One JSON document on stdout |
| `--org` / `--user` | `cli` | Tenant organization and user ids recorded for provenance |
| `--unlimited-ocr-url URL` | off | Ask Unlimited-OCR-2 at this OpenAI-compatible endpoint about pages where the engines disagree; its readings are suggestions, never exported (`kraken`/`ensemble`, `polytonic`/`ancient`/`byzantine` only) |
| `--calamari-model GLOB` | off | Add Calamari as a voter, see below (same limits) |
| `--proofread` | off | Have two vision models compare every line with the print, see below (same limits). **Sends page images and text to a provider** |
| `--proofread-models A,B` | `OMNIOCR_PROOFREAD_MODELS` | The two models for `--proofread`; `A,A` has one model read twice |

### Optional: Calamari as an extra voter

`--calamari-model CHECKPOINT` adds Calamari 2.x (GPLv3, run as a separate
`calamari-predict` process, never imported) as a voter on polytonic, ancient and Byzantine
pages. Calamari reads single lines, so it is given the pipeline's own line segmentation.
`CHECKPOINT` is a glob such as `models/calamari/*.ckpt.json`; several checkpoints are voted
inside Calamari. No Greek-polytonic Calamari model ships here, and the one tested
(Catena Lipsiensis early print) misreads the Didot-style fixtures, so treat this as a
mechanism, not an accuracy gain. Calamari migrates old checkpoints in place on first load
(`*.h5` becomes `*.h5_v3`), so point it at a copy. It needs its own environment: it installed with
Python 3.10 and TensorFlow 2.15, while Python 3.12 with TensorFlow 2.21 failed to resolve.

### Optional: Unlimited-OCR-2 for doubtful lines

[`baidu/Unlimited-OCR-2`](https://huggingface.co/baidu/Unlimited-OCR-2) is a document-OCR
vision model. On three scan pages of one book it had the best mean CER (0.068 against 0.097
for Kraken and 0.108 for Tesseract, measured through different input paths, so a rough
comparison). It can swap diacritics in ways that change meaning, so it never decides the text.
It is sent a page only when the engines read a line very differently or read nothing, and its
reading of each doubtful line is offered as a suggestion in the review UI. Exported text does
not change; the CLI only counts the suggestions, so use the flag there to see how many lines
are in doubt. The whole page image goes to the URL you give. For the review UI, set
`OMNIOCR_ENABLE_VLM=true` and `OMNIOCR_UNLIMITED_OCR_URL` (or `OMNIOCR_VLM_API_KEY` for a
cloud model). The server and cloud editions ignore all three and log a warning, because their
API returns only the exported text. Serve Unlimited-OCR-2 yourself behind an
OpenAI-compatible endpoint (SGLang on Linux with a GPU; nothing in this package imports
torch for it) and pass the URL:

```bash
omniocr run book.pdf --engine ensemble --unlimited-ocr-url http://localhost:30000/v1
```

### Optional: proofread every line with two vision models

`--proofread` has two models compare every recognized line with the print. It works for
`polytonic`, `ancient` and `byzantine`, never for Pontian, because a model may rewrite the dialect
as standard Greek. Corrections are suggestions; the exported text does not change.

**The page images and the text are sent to OpenRouter**, or to the server in `OMNIOCR_VLM_API_URL`,
and a paid provider bills them. The command prints the address, the models and the largest number
of requests before it sends anything. Set the key in `OMNIOCR_VLM_API_KEY`; a server of your own
that asks for no key needs none.

```bash
export OMNIOCR_PROOFREAD_MODELS=first/model,second/model   # or the same model twice
omniocr run book.pdf --proofread --out book.docx
streamlit run editions/desktop/review_ui.py                # open the same file
```

The answers are stored in `~/.omniocr/proofread`, so a second run sends nothing. They contain text
of the book. The review UI needs the same `OMNIOCR_PROOFREAD_MODELS` and `OMNIOCR_VLM_API_URL` to
find them, and never asks a proofreading model itself. It marks the changed words, shows the print
for lines the readings do not settle, and has a button that accepts the changes both readings agree
on for one page. Look through those first: on nine pages of four books, at most 2 of 242 agreed changes
were wrong ([measurement](docs/ENGINE_ACCURACY.md)). One of them replaced a spelling the book prints
with the standard one, a mistake that is easy to miss.

It reads polytonic, ancient and Byzantine pages; the CLI rejects the flag for any other
`--script` or for `--engine tesseract`. Expect minutes per page on a laptop GPU;
if the server fails or times out (600 s), it is skipped for one timeout's length rather than
retried. See [docs/ENGINE_ACCURACY.md](docs/ENGINE_ACCURACY.md).

### Contract for unattended callers

| Aspect | Behaviour |
|---|---|
| stdout | With `--json`, exactly one JSON document — safe to pipe to `jq`. |
| stderr | All progress and diagnostics, in every mode. |
| warnings | `warnings` in the JSON, and stderr: words read outside every line (`unplaced_text`, not in the output), an engine that failed beside another (`engine_failed`), characters without a meaning in the PDF's own text (`unusable_characters`), and characters that ALTO, PAGE and DOCX files cannot hold (`replaced_characters`). They do not change the exit code. |
| running heads | The output leaves out running heads and page numbers. `running_heads` in the JSON, and stderr, list each one with its page: check them, because a line that repeats need not be a head. `--keep-running-heads` keeps them. |
| other JSON keys | `failures` (pages that could not be read), `empty_pages` (pages without text), and `engines` (each with its device and circuit breaker state). `omniocr doctor --json` has `problems`, and `model_notes` about promoted models. |
| exit `0` | Ran with no page failures. **Not a claim of accuracy** — OCR always has an error rate. |
| exit `1` | Pipeline or export failed. Partial output may exist; check `failures`. |
| exit `2` | Bad arguments or missing input. |
| exit `3` | Environment problem — missing engine, language pack, or model. |

`omniocr eval` uses the same codes; see [Measure an engine](#measure-an-engine) for its baselines.

---

## Accuracy: the model matters more than the engine

On one page of real target material, the three older Kraken models span **0.038–0.264
CER** while Tesseract sits at **0.056**. The wrong Kraken model is far worse than
Tesseract; the right one is substantially better.

The default, `greek-polytonic_multibook`, was trained on 29 books. On 37 pages of five books it
had never seen, the ensemble scores **0.028 CER** with it.

**Never select a model by filename order.** The default is declared in
`models/manifest.json`. See [docs/ENGINE_ACCURACY.md](docs/ENGINE_ACCURACY.md) for the
per-variety numbers.

Tesseract remains the fast baseline and the source of word boxes for searchable PDF.

### Measure an engine

`omniocr eval` reads each page image in one split of a corpus, and compares the result with the
text file of the same name:

```
my-corpus/
  test/                 # or dev/, train/; choose with --split
    polytonic-1.png     # the name starts with the script
    polytonic-1.txt     # the correct text
```

```bash
omniocr eval --corpus my-corpus --split test --engine kraken --json
omniocr eval --corpus my-corpus --baseline baseline.json --tolerance 0.01
```

`--corpus` is `corpus` by default, a folder that this repository does not have. `tests/corpus` has no
split folders, so `eval` finds no pages there; the test suite reads it directly.

A baseline file has one entry for each **script**, not for each page:
`{"polytonic": {"cer": 0.05, "wer": 0.2}}`. Exit `1` means that a script is worse than its entry.
Exit `2` means that none is worse, but a script that was evaluated has no entry; `not_in_baseline` in the
JSON and stderr name it.

---

## Performance

`--engine tesseract` runs in **seconds per page**. `kraken` and the default `ensemble`
run Kraken, which measures in **minutes per page on CPU** — size process timeouts
accordingly, or a slow run reads as a hang.

`--workers N` processes pages concurrently. Note that Kraken recognition is serialized
per engine instance (its `rpred` path has no upstream thread-safety guarantee), so today
the flag mainly benefits Tesseract; see
[ADR-003](docs/adr/003-threadpoolexecutor-parallelism.md).

Ingest streams pages lazily, so a 2000-page book never lands in memory at once; with
`--workers K` at most `2K` pages are in flight. Page failures are isolated — one bad page,
an unreadable PDF page, or a page where every engine failed is reported on that page and
never kills the job. There is no checkpoint/resume: an interrupted run starts over.

---

## Pipeline

```
INGEST         PyMuPDF page streaming
     ↓
PREPROCESS     Grayscale → despeckle (Otsu and Sauvola only with --variants)
     ↓
LAYOUT         Kraken pageseg, falling back to Tesseract when it returns zero lines
     ↓
ROUTE          Script → engine selection
     ↓
RECOGNIZE      Tesseract · Kraken · Calamari (opt-in)
     ↓
RECONCILE      Script-aware / confidence-weighted vote
     ↓
SECOND LOOK    Unlimited-OCR-2 or cloud VLM (opt-in), only for pages with doubtful lines
     ↓
POST-CORRECT   NFC · diacritic validation · ligature and abbreviation expansion ·
               lexicon highlighting            ← all suggest-only
     ↓
ASSEMBLE       Paragraphs, hyphen joins, running heads, roles   (--structure)
     ↓
EXPORT         Running heads and page numbers left out
               TXT · Markdown · DOCX · searchable PDF · ALTO · PAGE-XML
```

Document structure recovery is opt-in and additive: paragraphs are a **view** over
untouched lines, every hyphen join records the exact character removed so it can be
reversed, and pages detected as multi-column are skipped rather than assembled wrongly.
See [docs/DOCUMENT_STRUCTURE.md](docs/DOCUMENT_STRUCTURE.md).

---

## Editions

One shared core (`packages/omniocr`); editions differ only in their composition root.

| Edition | Stack | Use for |
|---|---|---|
| **Desktop** | Streamlit | Single-scholar review and correction |
| **Server** | FastAPI + RQ + Redis | Headless batch processing |
| **Cloud** | FastAPI + Celery + Redis + Docker | Multi-tenant deployment |

```bash
# Desktop — review UI with polytonic keyboard and suggestion accept/reject
streamlit run editions/desktop/review_ui.py

# Server — API plus worker (any number of uvicorn workers; state lives in Redis)
export OMNIOCR_API_KEYS="my-secret-key:my-team"   # key:tenant,key:tenant
uvicorn editions.server.main:app --port 8000
rq worker --url redis://localhost:6379 omniocr

# Server or Cloud as containers (Redis is not published to the host)
export REDIS_PASSWORD=... OMNIOCR_API_KEYS="my-secret-key:my-team"
docker compose -f editions/server/docker-compose.yml up   # FastAPI + RQ
docker compose -f editions/cloud/docker-compose.yml up    # FastAPI + Celery
```

Both APIs take `Authorization: Bearer <key>`; without a configured key every
request is refused. Submit with `POST /ocr/submit`, poll `GET /ocr/status/{id}`,
download with `GET /ocr/result/{id}`. A tenant only ever sees its own jobs.
Other settings: `OMNIOCR_UPLOAD_DIR`, `OMNIOCR_RESULT_DIR`,
`OMNIOCR_JOB_TIMEOUT_S` (default 6 h), `OMNIOCR_RESULT_TTL_S` (default 7 days),
`OMNIOCR_UPLOAD_TTL_S` (default 7 days),
`OMNIOCR_DROP_RUNNING_HEADS` (default `true`),
`OMNIOCR_CORS_ORIGINS` and `OMNIOCR_ALLOWED_HOSTS` (default `localhost` only).

**The worker deletes old files.** When a job starts, it deletes results older than
`OMNIOCR_RESULT_TTL_S` and uploads older than `OMNIOCR_UPLOAD_TTL_S`. Download results before
then, and keep the upload limit above the longest time a job waits in the queue.

---

## Architecture

Clean hexagonal design; dependencies point inward.

```
interfaces → infrastructure → application → domain
```

- **`domain/`** — frozen dataclasses, `Result[T, E]`, zero I/O.
- **`ports/`** — `Protocol` interfaces (`IOCREngine`, `ILayoutAnalyzer`, `IExporter`, …).
- **`application/`** — orchestration, reconciliation, routing, structure assembly.
- **`infrastructure/`** — engine, export, and persistence adapters.
- **`composition/`** — dependency wiring per edition.

Two rules are CI-enforced rather than documented and hoped for:
`scripts/check_layering.py` fails the build on an inward dependency violation, and
`scripts/check_license_isolation.py` fails it on a GPL import reaching the core.

Full design of record: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Development

The tests run in CI on Ubuntu and Windows with Python 3.11 and 3.12, as do the other gates
below.

```bash
python -m pytest                                   # full suite
python -m pytest --cov=packages/omniocr/src/omniocr --cov-fail-under=80
ruff check packages tests editions scripts
ruff format --check packages tests editions scripts
mypy --strict --ignore-missing-imports --python-version 3.11 packages/omniocr/src
mypy --strict --ignore-missing-imports --python-version 3.11 --explicit-package-bases editions scripts
python scripts/check_license_isolation.py          # GPL containment
python scripts/check_layering.py                   # hexagonal boundaries
python scripts/gen_state_docs.py --check           # docs/STATE_MACHINES.md is current
python -m pytest tests/test_regression.py          # CER/WER regression gate
python -m bandit -r packages/omniocr/src/omniocr -s B101
python -m pip_audit --ignore-vuln GHSA-rr9w-vmjp-9cg9  # why: see ci.yml
```

Slow tests (Kraken inference, training) are skipped by default: `pytest --runslow`
includes them, and `pytest --runslow -m slow` runs only them.

The suite covers unit, property-based (Hypothesis), port-contract, end-to-end, and CER
regression layers. Faithfulness is machine-checked: a change that mutates recognized
text fails the build.

---

## Licensing

**OmniOCR core is MIT** (see [LICENSE](LICENSE)) and contains no copyleft code.

Two optional components are **GPLv3** and are deliberately kept at arm's length —
invoked as separate processes over stdin/stdout, never imported, never linked:

| Component | License | Status |
|---|---|---|
| Calamari OCR | GPLv3 | Optional `calamari` extra, subprocess-isolated |
| Polytone (polytonic reconstruction) | GPL-3.0 | Evaluated, not integrated — see [docs/POLYTONIC_RECONSTRUCTION.md](docs/POLYTONIC_RECONSTRUCTION.md) |

`scripts/check_license_isolation.py` fails CI if a GPL module is imported into the core,
so the boundary cannot erode silently.

> **If you redistribute OmniOCR commercially**, note that *shipping* a GPL component
> alongside it is a different question from *calling* one that the user installed
> themselves. Not bundling them is the unambiguous path. Get the distribution model
> reviewed by counsel before shipping — this file is not legal advice.

---

## Documentation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Design of record — read before non-trivial work |
| [ENGINE_ACCURACY.md](docs/ENGINE_ACCURACY.md) | Measured CER per engine and model |
| [DOCUMENT_STRUCTURE.md](docs/DOCUMENT_STRUCTURE.md) | Paragraphs, hyphens, running heads |
| [POLYTONIC_RECONSTRUCTION.md](docs/POLYTONIC_RECONSTRUCTION.md) | Diacritic-check feasibility study |
| [MODEL_CHOICE.md](docs/MODEL_CHOICE.md) | Which vision model does which job, with the measurements |
| [VLM_COST_OPTIMIZATION.md](docs/VLM_COST_OPTIMIZATION.md) | Tuning VLM spend |
| [RUNBOOK.md](docs/RUNBOOK.md) | Operational procedures |
| [adr/](docs/adr/) | Architecture decision records |
| [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) | Process and disclosure |

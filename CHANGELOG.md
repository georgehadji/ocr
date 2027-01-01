# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project's first tagged release is `v0.2.0`. Every change up to that
release is listed under `[0.2.0]`; add new changes under `[Unreleased]`.

## [Unreleased]

### Removed — two settings that did nothing

- `OMNIOCR_DESKTOP_MODE` and `OMNIOCR_ENABLE_CALAMARI`, with the `Settings` fields `desktop_mode` and `enable_calamari`.
  They were read and never used. A variable that is still set is ignored. `--calamari-model` adds Calamari.

### Changed — the documentation matches the code

- `README.md` describes the corpus folder and the baseline file of `omniocr eval`, the options `--calamari-model`,
  `--proofread` and `--proofread-models`, more JSON keys, and how to run the slow tests.
- `docs/RUNBOOK.md` lists all settings of the server and cloud editions, the fonts that the searchable PDF looks for,
  and what to do about a cut-off answer and a missing baseline entry.
- `docs/ARCHITECTURE.md` and `docs/DOCUMENT_STRUCTURE.md` describe the current preprocessing, export and running-head
  rules. Older plans and audits stay as they were, with a short note where they no longer match.

### Changed — small fixes in the command line, the settings and the vision model reader

- `omniocr eval --baseline` no longer passes when the file has no entry for a script that was evaluated. It names those
  scripts on stderr and in the new JSON key `not_in_baseline`, `ok` is false, and it exits with 2. The results are still
  printed. If another script exceeded its baseline, both are reported and the exit code is 1. The file needs one entry
  for each script (`modern`), not for each page (`modern-1`). A file that cannot be used is refused before the
  evaluation starts.
- `omniocr run` refuses `--max-pages` below 1, and `--variants` other than 1, 3 or 4, before any work starts.
- A vision model's answer that was cut off at the token limit counts as a failure, not as a whole page. The engines'
  text stays as it is. Each doubtful line is flagged `vlm_unavailable`; a page on which the engines read nothing gets a
  warning that names the error, as it now does for every failure of a vision model.
- A page is sent to the cloud vision model a second time only when the server is slow, busy or broken. An answer that
  was cut off, or that has no lines in the expected form, is no longer asked and paid for again.
- A line whose box starts a little off the page no longer makes the whole answer fail.
- The text form (`repr`) of the vision model reader no longer contains any part of its key.
- An empty `OMNIOCR_UNLIMITED_OCR_URL` means that it is not set.
- A slow call that started before an engine's circuit opened no longer closes it or makes the wait longer.

### Changed — ALTO and PAGE files pass their official schemas

The exports now pass ALTO 4.4 and PAGE 2019-07-15. No information is lost, but fields that the schemas do not allow have
a new place. The recognized text, the boxes and the line IDs are as before.

| ALTO, before | ALTO, now |
|---|---|
| `TextLine/@ENGINE` | `Description/Processing/processingSoftware/softwareName`, in the entry that `TextLine/@PROCESSINGREFS` names |
| `TextLine/@MODEL`, `@MODEL_HASH` | the lines `model=` and `modelHash=` of `processingStepSettings` in the same entry |
| `TextLine/@REGION_TYPE` | `Tags/LayoutTag` with `TYPE="REGION_TYPE"`; the value is `LABEL`. `TextLine/@TAGREFS` names it |
| `TextLine/@AGREEMENT`, `@SCRIPT` | `Tags/OtherTag` with `TYPE="AGREEMENT"` or `"SCRIPT"`, in the same way |
| `TextLine/@READING_ORDER` | the position of the line's `ElementRef` in `ReadingOrder`, which has one `OrderedGroup` for each page. Equal numbers keep the order of the file |
| `TextLine/@WC` | `String/@WC`, which already held the same value |
| `Description/OCRProcessing`, always empty | removed; `Description/MeasurementUnit` is new and says `pixel` |

| PAGE, before | PAGE, now |
|---|---|
| `TextLine/@regionType`, `@agreement` | `TextLine/UserDefined/UserAttribute` with that `name`, beside `engine`, `model` and `modelHash` |
| `Unicode/@script` | `UserAttribute` with `name="script"` |
| `Unicode/@conf` | `TextEquiv/@conf` |
| `UserDefined` before `TextEquiv` | `UserDefined` after `TextEquiv` |
| not written | `TextLine/@index` is the reading order, and `TextRegion/Coords` is the outline of the lines |
| not written | `Metadata`, which PAGE requires |

- The two dates in the PAGE `Metadata` are those of the last engine run recorded for the page. Two runs over the same
  input therefore give PAGE files with other dates. A page with no recorded date, such as a blank one, has the
  placeholder 1970-01-01, and `Comments` says so.
- A blank page has no `TextRegion` in PAGE.
- One case is still not valid PAGE: a document of one page that could not be read. PAGE requires a `Page`, and an empty
  one would look like a blank page. The file holds the reason in a comment.

### Changed — exporters

- **The PAGE export of a document with several pages is now a ZIP archive**, because a PAGE file describes one page.
  It holds `page-0001.xml`, `page-0002.xml` and so on, with the real page numbers. A document of one page is still one
  XML file. A script that reads the old file must open the archive and read each `.xml` entry; each entry has the same
  root element with one `Page`. A page that could not be read has no XML file: `page-0003-failed.txt` gives the reason.
- `omniocr run --format page` stops with exit code 2 before the run when `--out` ends in `.xml` and the input has
  several pages, or in `.zip` and it has one page. The message gives the name to use. Without `--out` the right
  suffix is chosen.
- The ALTO export puts the lines of a page in a `TextBlock`. A script that looks for `TextLine` directly below
  `PrintSpace` must look one level deeper.
- ALTO and PAGE files name the reason in a comment when a page could not be read.
- A character that XML does not allow becomes U+FFFD in ALTO, PAGE and DOCX files. Before, the DOCX export failed and
  the other two wrote a file that no XML reader opens. The CLI gives the number for each page on stderr and in `--json`
  as the new warning type `replaced_characters`.
- The searchable PDF no longer gets a second copy of text that the PDF already holds. Lines that a reviewer changed,
  and pages that were recognized, are written as before.
- One `SearchablePdfExporter` can export more than once.

### Fixed — unusable PDF text layers, and hyphens that do not break a word

- For a Greek `--script`, a PDF page's own text is no longer used when its characters are unusable: at least 2% have no
  meaning (replacement characters, or private-use characters inside a word), or most letters are accented Latin, the sign
  of an old Greek encoding. The page is then recognized from its image, and the log names the page and the reason. A page
  below 2% is used, and gets a page warning with the number of such characters, in the review UI, on stderr and in
  `--json` as `unusable_characters`. The server and cloud job status counts the page in `pages_warned`. Pages in plain Latin letters, such as a
  bibliography, keep their exact text.
- With `--structure`, a hyphen next to a digit (`1821-` / `1825`) and two dashes at the end of a line no longer join the
  two lines into one word.
- `--structure` now looks joined words up in the word lists, without the punctuation around them. Before, no list reached
  it, so every join was marked as unverified.

### Changed — the Kraken model is never chosen by filename

- A `models/manifest.json` that cannot be read is an error that names the file. Before, it counted as an empty one. The
  CLI and `scripts/train_kraken.py` end with exit code 3, the review UI shows the error, and the server and cloud
  workers log it and fail the job.
- When the manifest names no default, or the default's file is missing, the only other model is used, with a note on
  stderr. With several models it is an error that lists them. Before, the first filename won. The default itself is
  chosen as before.
- A promoted model is used only while the promotions it continues from started at the current default, because it was
  measured against that model and no other. `promoted.json` has a new key for this, `parent_hash`. Promotions stored
  without it are still used. `scripts/train_kraken.py` says when recognition will not use the model it just promoted,
  in `--json` as `used_by_default`.
- A damaged record in `promoted.json` is skipped and the others are used.
- `omniocr doctor` reports a manifest it cannot read, a default it cannot find among several models, and damaged
  promotion records as problems. It lists promotions of unknown parent, and promotions that are not used, as notes, in
  `--json` under `model_notes`.

### Fixed — training that mixed books, and runs that could not succeed

- A correction now records which document it is from. Page numbers and line ids repeat in every book, so a line of one
  book could be cut from a page of another. The corrections store is brought up to date when it is opened.
- **Corrections committed before this version have no document and are left out of training.** Nothing says which book
  they are from. They stay in the store, and `scripts/train_kraken.py` counts them.
- Only the newest correction of a line is used. Before, a line that was corrected twice was trained on with both texts.
- `scripts/train_kraken.py --document book.pdf`, once for each book, renders the corrected pages itself. `--pages-dir`
  still works when the store holds corrections of one document.
- Training uses only the lines of this run. It also used the ones that an earlier run left in the output folder.
- The script reads `~/.omniocr/corrections.db`, where the review UI commits, and no longer `corrections.db` in the
  current folder. A missing or damaged store ends with exit code 3. Before, it looked like a store with no corrections.
- The base model is measured before training, so a held-out set that is too small, or that the base model reads without
  an error, ends the run at once.
- `omniocr eval` and the promotion check count a line break in the ground truth as a space. Before, each one was an
  error, so their figures for texts of several lines go down. The figures in `docs/ENGINE_ACCURACY.md` and
  `tests/corpus/engine_baselines.json` were not measured this way and do not change.

### Changed — fewer lines are taken for running heads, and each one is listed

- A line that two neighbouring pages share, such as a speaker's name or a refrain, is no longer left out of the exported
  file. A running head must come back on three pages, or on two when the facing pages have their own head.
- Each edge of a page gives at most one head and one page number, so a name under a head stays.
- A bare number counts as a page number only when it goes up with the pages. Table values stay. A number that lost one
  dash in the scan (`—15`) is now recognized beside other page numbers.
- A line that a person accepted or edited in the review UI is never left out.
- The CLI lists each line that it left out on stderr and as `running_heads` in `--json`; the review UI lists them too.
  A repeated line need not be a head, so check the list.
- Server and cloud: `OMNIOCR_DROP_RUNNING_HEADS=false` keeps these lines in the result. The job status counts the ones
  that were left out in `running_heads_dropped`.

### Added — warnings for text outside the lines and for a failed engine

- A word that an engine read where no line was found is now reported. Before, it was dropped without a trace. The review
  UI lists these words with the line each is nearest to, and `omniocr run` prints them. They are not exported.
- When one engine fails on a page that another one read, the page says so. Before, only the log did.
- `omniocr run --json` has a `warnings` list, and a finished job's status has `pages_warned`. Warnings do not change the
  exit code.
- A word inside two lines goes to the smaller one, when one line lies inside the box of a larger one.

### Fixed — settings that never reached the containers

- Both `docker-compose.yml` files pass on `OMNIOCR_MAX_UPLOAD_BYTES`. It was documented but ignored in a container.
- The runbook no longer lists `OMNIOCR_CACHE_TTL`, which nothing reads.

### Fixed — images and PDF pages that were read badly or not at all

- 16-bit, 12-bit and floating-point images, and images with a transparent background, are no longer read as blank pages.
- A photo that is stored sideways is turned upright. The second image of an MPO file, which some phones write, is no
  longer read as a page.
- Despeckle keeps more accents, breathings and dots on images below 300 DPI. It assumed 300 DPI before.
- A PDF page larger than A0 is read at a lower resolution, with a warning in the log, so that it cannot use up the
  memory. An image over 150 million pixels is a failed page.
- A review session saved for such a photo or page opens with each line that its text names for certain in place. Saved
  lines whose text stood on the page more than once wait in the list of unplaced lines, in any session saved before this
  version. Nothing is dropped.
- `scripts/train_kraken.py` reads the page images the same way, so that it crops a turned photo where the review did.
- A PDF with a few other bytes before its header is read as a PDF. The API still refuses such a file with a 400.

### Fixed — uploads and jobs in the server and cloud editions

- An upload without a valid key, or over the size limit, is refused before its body is read. An upload that does not
  declare its length is cut off at the limit.
- `OMNIOCR_JOB_TIMEOUT_S` ends a job. Before, the page being read at that moment was marked as failed and the job went on.
  The job now fails with "the job reached its time limit". A page that is already being read is finished first, so the
  check comes a minute early.
- **Old files are now deleted. Nothing deleted them before.** When a job starts, the worker deletes results older than
  `OMNIOCR_RESULT_TTL_S` (7 days) and uploads older than the new `OMNIOCR_UPLOAD_TTL_S` (7 days). Copy any older result
  you want to keep before you update. A job that waits in the queue for longer than `OMNIOCR_UPLOAD_TTL_S` loses its
  upload and fails, so keep that setting above your longest wait. Only files the editions named themselves are deleted.

### Fixed — suggestions on the wrong word, and notes missing from reviewed files

- A suggestion no longer moves to another copy of its word. With two proposals for a word that stands in a line twice,
  "Accept all reversible" applied both, the second one to the other copy. Single clicks could do the same.
- An accepted suggestion that makes its word longer is no longer offered again. A second click damaged the word.
- "Accept all reversible" now leaves these for the reviewer: lines already accepted or edited, words with more than one
  proposal, and suggestions that replace the whole line. The review UI says how many lines it will change.
- Files from the review UI say which pages could not be read, as the CLI's do. Before, such a page looked blank.
- The review UI draws a page's image when the page is opened. Before, it kept an image of every page in memory.

### Fixed — saved review work on the wrong line, or lost

- A reopened session puts a correction back on the line it was made on, found by its OCR text and, where a page repeats
  that text, by its place. Before, it went to whichever line had the same number, so a change in line finding moved it.
- A correction whose line cannot be found for certain is listed in the review UI, to place or discard. It is never applied,
  exported or committed on its own, and each save keeps it. **Sessions saved by an older version did not record the
  lines, so all their corrections are listed this way once.**
- Opening a second file after recognition failed for the first no longer applies the first file's corrections to it.
- A session file that cannot be read no longer blocks its book. It is renamed to `….damaged-<time>`, never deleted, and
  the review UI names it. Sessions are written whole or not at all, and a failed save is reported.

### Fixed — `omniocr run` could replace its own input

- `--out` naming the input file, also through a link, is refused with exit code 2 before any work starts.

### Fixed — settings that never reached the containers

- Both `docker-compose.yml` files now pass on `OMNIOCR_ALLOWED_HOSTS`, `OMNIOCR_CORS_ORIGINS`, `OMNIOCR_JOB_TIMEOUT_S` and
  `OMNIOCR_RESULT_TTL_S`. They were ignored before, so an API in a container answered only to `localhost`.
- The Docker images hold only what they need to run. Before, nearly every other file in the checkout was copied in too.

### Changed — the default Kraken model is trained further

- `greek-polytonic_multibook.mlmodel` keeps its name and has new contents, trained on 29 books instead of 20 and on lines
  set in free Greek fonts. On 37 pages of five books it was not trained on, wrong characters fall from 3.2% to 2.8% and
  wrong words from 14.2% to 11.9%. After updating, run `git lfs pull`.
- In the test book set in a Porson typeface, ν is read as υ once instead of 73 times.

### Fixed — Latin words lost with `--lang grc`

- With only Greek language packs for Tesseract, a line where Kraken read a Latin word correctly was given to Tesseract,
  which cannot read Latin letters. Such a line is now decided by confidence, as every other line is.

### Changed — a new default Kraken model, trained on 20 books

- `greek-polytonic_multibook.mlmodel` replaces `greek-german_serifs_bsb10234118.mlmodel`. On 37 pages of five books it was
  not trained on, wrong characters fall from 11.1% to 4.5% and wrong words from 42.1% to 17.1%.
- Its licence is CC-BY-SA-4.0, because its training text comes from Wikisource. The older models stay available with `--model`.
- After updating, run `git lfs pull` to get the file.

### Added — `omniocr run --proofread`

- Two vision models, or one reading twice, compare every line with the print. Corrections both make are
  suggestions marked `proofread_agreed`; the rest is `proofread_disputed`. **The exported text never
  changes.** Off by default. Only for `polytonic`, `ancient` and `byzantine`.
- Page images and text go to OpenRouter, or to `OMNIOCR_VLM_API_URL`. The command names the address, the
  models and the largest possible number of requests before it sends anything.
- The models come from `OMNIOCR_PROOFREAD_MODELS` or `--proofread-models A,B`, the key only from
  `OMNIOCR_VLM_API_KEY`.
- Answers are stored in `~/.omniocr/proofread`, so a second run over the same book sends nothing. The
  files contain text of the book.
- `--json` gains a `proofread` object. A page with a failed reading gives exit code 1; the output is
  still written.
- The review UI shows the stored answers and never asks for new ones. It marks the changed words, shows
  the print for disputed lines, lists text without a place, and names the command for pages without
  answers. A button accepts the changes both readings agree on, for one page at a time; it skips every
  line the reviewer edited or accepted.

### Changed — exported files no longer contain running heads and page numbers

- Every format from the CLI, the server and cloud editions, and the review UI leaves them out. Before, only
  `--drop-running-heads` did. `omniocr run --keep-running-heads` exports them as before.
- The CLI and the review UI say how many lines were left out; `--json` gains `running_heads_dropped`.
- A head is recognized because it repeats on nearby pages, so a single page keeps its head and loses only a
  page number written like `— 7 —`.

### Changed — the cloud page reader's default model is Claude Sonnet 5.6

- It was `google/gemini-3.5-flash-lite`, which failed on two of five measured pages (one was a lost connection)
  and stopped early on a third. `anthropic/claude-sonnet-5.6` read all five, with the fewest errors on average.
  **A page costs about $0.03 instead of $0.004.** Only pages with doubtful lines are sent, and only when the
  cloud reader is switched on. See `docs/MODEL_CHOICE.md`.

### Fixed — the cloud page reader could stop in the middle of a dense page

- `VLMEngine` allowed 2,048 tokens for an answer; a dense polytonic page needs more than that. It now allows
  8,192. `scripts/check_unlimited_ocr.py --models` compares models for this job, and
  `docs/MODEL_CHOICE.md` says which model does which job.

### Changed — a vision model checks doubtful lines instead of voting

- `--unlimited-ocr-url` and `OMNIOCR_VLM_API_KEY` no longer add a voter to every page. The model is
  sent a page only when Kraken and Tesseract read some line at least 15% differently, when only one
  of them read it, or when they read nothing. Off by default, as before.
- Its reading of a doubtful line is a suggestion in the review UI (`vlm_reading`) and never the
  exported text. **CLI, server and cloud exports therefore no longer contain any vision-model text**;
  the CLI only counts the suggestions.
- A reading more than 35% away from every engine's is withheld and the line flagged
  (`vlm_divergent`). Lines that cannot be found in it are flagged `vlm_not_located`, and every
  doubtful line is flagged `vlm_unavailable` when the model cannot be reached.
- A page the engines read nothing on carries the model's text as `DocumentPage.unverified_text`,
  shown in the review UI and never exported.
- "Accept all reversible" skips every vision-model suggestion, so an unread guess cannot become training data.
- With both models configured, Unlimited-OCR is asked first and the cloud VLM only if it fails.

### Fixed

- Kraken no longer cuts the lines of a noisy scan into strips. It took broken letters for small ones; the lines are now
  looked for again with larger letters. On 52 such pages the wrong characters fell from 39% to 4%. An accent boxed a
  second time inside its own line is no longer read twice.
- Kraken now reads pages with a printed photo. It found no lines on them, so Tesseract read the whole page
  alone. The lines are now looked for on a copy without the photo; recognition still reads the original
  image. On the 12 photo pages of one book the wrong words fell from 35% to 7%.
- A photo no longer cuts a paragraph in two. Its caption, and specks read as text on it, now come after the
  paragraph, as paragraphs of their own. This applies when the text visibly goes on below them: a full line
  above, and below a line that starts at the left edge with a small letter.
- Text beside a photo is no longer cut into false paragraphs where its left edge is ragged. Four or more such
  lines in a row are measured against their own left edge instead of the page's.
- In a dialogue, an indented line that begins with a dash now always starts a paragraph. The answer to a speech
  of one full line used to be joined to it.
- Text beside a caption or another column is no longer cut in the middle. Each column is now read to its end
  instead of following Kraken's line order. On a book of 68 scored pages the wrong words fell from 689 to 650.
- Verse printed in two columns is no longer mixed when Kraken joins both columns into one line. On the same
  book the wrong words fell from 650 to 580, all on two pages.
- The review UI no longer fails on going back to an early page after more than 20 pages were opened. Its
  image cache could drop the page it had just loaded.
- An `OMNIOCR_VLM_API_KEY` that ends in a line break now works. Before, every call failed, and the error
  text contained the key. A key that cannot be sent at all is refused before the first call, without
  showing it.
- The server and cloud editions no longer send page images to a vision model. With
  `OMNIOCR_ENABLE_VLM` on they sent pages to the model behind `OMNIOCR_UNLIMITED_OCR_URL` or
  `OMNIOCR_VLM_API_KEY` and discarded its answers, since their API returns only the exported text.
  They now ignore all three settings and log a warning when the switch is on. Of the editions, only
  the desktop review UI uses these settings.
- A vision model's suggestion no longer completes a word the print cuts across two lines (`ἀκό-`
  became `ἀκόμη` while `μη` stayed on the next line). The word is cut where the line cuts it.
- Accepting a suggestion in the review UI now sticks. The line's text box remembered the old text
  and wrote it back on the next redraw, for "Accept", edit mode and "Accept all reversible" alike.
- 19 lines of the three scan references in `tests/corpus/` now match the printed page. The Tesseract
  baselines were measured again and are slightly lower (mean CER 0.1081 to 0.1058).

### Removed

- `infrastructure/grounding.py` (`GroundedEngine`, `GroundingGuard`). It compared box positions so
  that vision models could vote; comparing the text itself replaces it.

## [0.2.0] - 2026-11-22

### Added — the implicit state machines are explicit (PR #43)

Lifecycles that lived in scattered strings and flags are each a `StrEnum` plus a transition table
(`domain/state.py`); `docs/STATE_MACHINES.md` is generated from them and `scripts/gen_state_docs.py
--check` is a CI gate. Plan and per-machine notes: `docs/STATE_MACHINES_PLAN.md`. Every wire and file
value is unchanged; changes to JSON are additive.

- **OCR job**: `/ocr/status/{job_id}` gains `reason` (client-safe, includes the failing stage) and
  `pages_total` / `pages_failed`; a `done` job whose result file is gone reports `result missing`.
- **Review session** (desktop): a dirty badge, a confirm before New session discards edits, and the
  page is restored on reload.
- **Pages and events**: `PageFailure.stage` records where a page failed; failure kinds and event
  names are enums. `run --json` failures carry `stage` when known.
- **Training**: a run ends as `promoted`, `refused`, `no_corrections` or `no_samples`, and a failed
  run can no longer corrupt the model registry. `scripts/train_kraken.py` gains `--json` (one object,
  also for usage errors and crashes) and `--strict-exit` (exit 4 refused, 5 nothing to train; without
  it both still exit 0).
- **Hyphenation and suggestions**: join verdicts and suggestion kinds are typed. `unjoin` now
  restores a kept hyphen and the whitespace around a line exactly.
- **Infra visibility**: the circuit breaker logs `state_transition` and exposes `state`; Kraken
  reports `device_fallback`; `omniocr run --json` gains `engines` (`name`, `device`, `breaker`);
  `Settings.problems()` flags a VLM switch that disagrees with its key or URL, logged as warnings
  (never raised) and listed by `omniocr doctor`, which now reports an unreadable `OMNIOCR_*` value as a
  problem instead of crashing.

### Fixed — review findings on the state-machine work

The desktop review UI no longer prints the first characters of the VLM API key (it says "VLM
enabled"). A queue that matches `IJobQueue` without subclassing it is served from its `state` when it
has no `status`. The unused `_CALAMARI_AVAILABLE` / `_VLM_AVAILABLE` import guards are gone; the
imports cannot fail.

### Added — page workers on the server and cloud editions

`OMNIOCR_MAX_WORKERS` (default 1, so nothing changes unless it is set) now reaches the pipeline
that server and cloud workers build, as `--workers` already did on the CLI. Both compose files
pass it through. `docs/RUNBOOK.md` already listed this variable, but nothing read it. On 7 corpus
pages: 52 s at 1 worker, 33 s at 4, with byte-identical text.

### Added — `/metrics` on the server and cloud editions

`GET /metrics` serves Prometheus text behind the same Bearer key as the other routes, with no
tenant labels. The API counts requests (by route template and status) and accepted jobs. Workers
count pages (completed or failed), page duration, failures by error type, and jobs with their
duration, through a `PageMetricsBus` on the pipeline's event bus. The API and the workers are
separate containers, so both compose files share an `omniocr-metrics` volume and set
`PROMETHEUS_MULTIPROC_DIR`; a scrape adds up every process's counters. `prometheus-client` joins
the `server` and `cloud` extras only, so desktop stays free of it. `create_ensemble_pipeline`
gained an optional `event_bus`. See `docs/RUNBOOK.md`.

### Changed — `scripts/train_kraken.py` builds on the promoted model by default

`--base-model` is now optional. Without it the script starts from the newest promoted model for
`--script` (default `polytonic`, as in `omniocr run`), else the manifest default, and says which on
stderr. A fine-tune therefore continues from the last promotion instead of from whatever file was
named. An explicit `--base-model` still wins.

### Fixed — MLflow registration, found by installing MLflow

The MLflow path had never run: MLflow was not installed, so every test and run skipped it. With
MLflow 3.18 the default `--mlflow-uri file:./mlruns` is refused (file stores are in maintenance
mode), so the default is now `sqlite:///mlflow.db`. A failed MLflow run no longer fails a
promotion whose model is already stored in `models/promoted/`; it is logged as a warning. A sqlite
store writes artifacts under `./mlruns`, which is now gitignored.

### Added — a promoted model is now used by recognition

Training promoted a model but nothing read the registry: `promoted_for_script` returned `None` and
the in-memory registry died with the process. `FileModelRegistry` copies the promoted weights to
`models/promoted/` beside a `promoted.json` (measured CER/WER, sample count, hash). When no
`--model` is given, `resolve_kraken_model` now uses the newest promotion for the run's `--script`,
re-hashing the file first, and says so on stderr. `--model` still overrides it; a script with no
promotion keeps the manifest default. MLflow, when configured, records the run on top of the file
registry. `models/promoted/` is gitignored.

### Fixed — `scripts/train_kraken.py` could not train

The script passed no page images, so no correction could be cropped into a training line, and the
trainer was handed the exporter's `train.json` while expecting its directory. Run end to end for
the first time, on a held-out page, it trained, evaluated, and promoted a model (CER -23.7%). New
flags: `--pages-dir` (page images named `<page number>.<ext>`) and `--min-samples`. `KetosTrainer`
accepts the manifest path or its directory. Registering the promoted model is a no-op unless
`mlflow` (the `training` extra) is installed, and `promoted_for_script` never returns a model, so a
promoted model is not yet picked up by recognition.

### Changed — blank pages no longer fail `omniocr run`

A page with no text counted as a failure, so almost every book exited 1 for its blank leaves. Now
such pages (`EmptyPage`) are listed apart — `empty_pages` in `--json`, a line on stderr otherwise —
and do not change the exit code. A page that failed for another reason still exits 1, and so does
a run where every page was empty (a wrong model or script, not a book). The `failures` list in
`--json` now holds only real failures.

### Fixed — failed pages are visible in every export

PR #32 added a note for a page that could not be read, but only to Markdown. DOCX, plain text
and searchable PDF still showed an empty page that looked blank. DOCX and TXT now carry
`[Page N could not be read: <reason>]` (italic in DOCX); the searchable PDF gets a visible text
annotation on that page, so its source image is left untouched. ALTO and PAGE-XML are unchanged.

### Fixed — Kraken fine-tuning could not run

`KetosTrainer` called `python -m kraken train` with options Kraken 7 does not have, so the A2
fine-tuning path had never run. It now calls Kraken's `ketos train` (`--format-type path`, a path
list passed with `--training-data`, `--device` on the `ketos` group, early stopping off, learning
rate 1e-4) and copies the best `best_*.mlmodel` to `ketos_finetuned.mlmodel`. `TrainingDataExporter`
writes a `.gt.txt` sidecar beside each line image, which is what `ketos` pairs by name. The `decay`
parameter is gone: `ketos` has no such option. A leave-one-page-out run on the real scans cut
character errors about 18% and word errors about 29% (see `docs/ENGINE_ACCURACY.md`).

### Fixed — server and cloud images, job status, model default

A live run of the cloud stack found the image could not OCR a page (PR #30 fixed its
dependencies). This follows up on what that run left open:

- **Kraken's model default** is resolved in one place. `Settings.kraken_model_path` defaults to
  `""`, which Kraken read as the working directory, so the server, cloud and desktop editions
  could not load a model unless the operator set `OMNIOCR_KRAKEN_MODEL_PATH` by hand. The CLI's
  manifest-default lookup moved to `model_manifest.resolve_kraken_model`, and
  `create_ensemble_pipeline` uses it when the path is empty. The cloud Dockerfile no longer
  hard-codes a model name that duplicated `models/manifest.json`.
- **A job whose pages all failed** is now FAILED. A failed page stays in the document with its
  failure, so such a run produced an empty result and the job ended `done`.
- **The server edition** has a Dockerfile and `docker-compose.yml` (FastAPI, an RQ worker, and
  password-protected Redis), and CI builds the image. Both image jobs now import `cv2`,
  `pytesseract` and `structlog` and resolve the default model, since each was missing once and
  failed only when a job ran.
- **Git LFS models.** The Kraken models are committed as LFS pointers, but no repo rule said
  so: only a machine-wide attributes file made LFS work, so a fresh clone, CI and every image
  built from one held ~130-byte stubs instead of models. `.gitattributes` now tracks
  `models/*.mlmodel`, the image jobs `git lfs pull` the manifest default and verify its pinned
  hash inside the built image, and a pointer file is refused with a message saying to run
  `git lfs pull`.
- **Failed pages are visible in Markdown.** A page that failed was exported as an empty
  `## Page N` section, indistinguishable from a blank page, so a partly failed book looked
  complete. It now carries `> **Page N could not be read:** <reason>`. The server and cloud
  results are Markdown, so they show it too.
- Docs: Calamari described as the opt-in line voter it is (not a 5-model page ensemble),
  CONTRIBUTING lists every gate CI runs, and the install lines name the `tesseract` and
  `desktop` extras.

### Fixed — Calamari wired and tested; dead code removed (audit remediation PR9)

- **Calamari** now works against real Calamari 2.x and is reachable from the CLI
  (`omniocr run --calamari-model CHECKPOINT`). The adapter passed `--files`, which Calamari
  2.x rejects with `UnknownArgumentError`, and parsed a `{"texts": [...]}` stdout that it never
  prints, so it returned an error on every page; its tests only parsed that invented format.
  It now segments lines with the pipeline's own analyzer (Calamari reads lines, not pages),
  runs one `calamari-predict` process per page, and reads the per-line `.json` files.
  Checkpoints resolve through `.json`, because Calamari renames `.h5` files on first load.
  A real-binary test runs when `calamari-predict` and `OMNIOCR_CALAMARI_MODEL` are present.
- **[20]** Deleted `RegistryAwareRouter`, `ScriptRouter`'s unused model-registry path
  (`_PromotedResolver`, `EngineFactory`, `engine_map`, `_build_engine_on_checkpoint`; no
  composition root passed a registry), `refuse_unless_test_split` and `EngineFamily`.
- **[20]** One diacritic check: `model_selection` now counts `post_correction.diacritic_violations`
  instead of keeping a copy. A base character with both a double breathing and a double accent
  now counts as two violations in the model-selection score, not one.
- Docs and docstrings aligned with the code (layout fallback, composition package, cloud/server
  worker claims, test pointer, lexicon comment).

### Fixed — desktop review UI (audit remediation PR8)

- **[9]** Edit mode no longer raises `NameError` (`bar` and `badge` were bound
  only in view mode): the per-line block is split into `_render_line_view` and
  `_render_line_edit`. OCR text is HTML-escaped once, in `line_view_html`, so
  `καὶ <τὸν> λόγον` stays visible; the engine-comparison pane is escaped too.
- Editing a line that already had an accepted suggestion is no longer silently
  lost. Accepted text outranks edited text, but typed edits and glyph inserts
  always wrote to `edited_lines`, so they were shadowed and the text box snapped
  back. `_commit_edit` now writes to the accepted store for an accepted line,
  and typing the OCR text back clears both stores.
- **[S4]** Image uploads no longer go to PyMuPDF as a PDF. `page_images` renders
  PDFs, and reads PNG/JPEG/TIFF with the ingest frame handling, so a multi-page
  TIFF gives one image per page.
- "Undo last action" reverses the true last write (`UndoLog`), even when a key
  was set twice, and works across accepted and edited lines. It also clears the
  text box's remembered text, which used to write the undone edit straight back;
  "Clear all corrections" had the same problem.
- `persist_reviewed_lines` writes its rows through `ICorrectionStore.append_many`,
  one transaction: a failure partway saves nothing, so a retry does not duplicate
  rows.
- The reading-order overlay scales the boxes to the page image (they are in
  300 dpi pixels; the pane image is 150 dpi), and the searchable-PDF button
  reports an image upload or missing Greek font as an error via
  `SearchablePdfExporter.create`.
- New `desktop` extra (`streamlit`); CI installs it and runs the UI through
  Streamlit's `AppTest` (`tests/test_review_ui.py`).

### Fixed — server and cloud editions (audit remediation PR7)

- **[6], [7]** Job state comes from the queue (`IJobQueue`: `RqJobQueue`,
  `CeleryJobQueue`), not an in-process `_jobs` dict, so the APIs no longer need
  a single uvicorn worker. RQ jobs get a 6 h timeout (default was 180 s) and a
  7-day result TTL. The worker writes `<job>.md` atomically; the API serves it
  once the queue says DONE.
- **[8]** The upload is validated once, at submit, against its real filename.
  The worker's hard-coded `"upload.pdf"` re-check is gone, so PNG uploads work.
- **[12]** `job_id` is always server-generated. Every route needs
  `Authorization: Bearer <key>` (`OMNIOCR_API_KEYS`, constant-time compare); a
  job is visible only to its tenant. CORS and trusted hosts default to
  same-origin and `localhost`. Redis is no longer published or open.
- **[S5]** A Redis/broker outage at submit is a 503 and removes the stored upload.
- **[S6]** Handlers are plain `def`; uploads stream to disk with the byte limit
  enforced while copying (413), and the queue carries the path, not the bytes.
- **[S7]** The cloud image installs Tesseract with `ell` and `grc`, installs the
  package non-editable, and runs as a non-root user. CI builds it and checks
  the language packs.
- The Celery broker now follows `OMNIOCR_REDIS_URL` (it was hard-coded to
  localhost, ignoring the compose env), and the unused `max_retries` is gone.

### Fixed — export and CLI (audit remediation PR6)

- **[17]** Searchable PDF text lands inside its box on `/Rotate` 90/180/270
  pages: baselines go through `page.derotation_matrix` and text is rotated with
  the page. Before, it was placed in the unrotated page's space.
- **[18]** `SearchablePdfExporter.create` rejects a non-PDF source and a missing
  or non-Greek font up front. `omniocr run --out x.pdf` on a PNG now exits 3
  before recognizing page 1 instead of failing at export.
- **[S8]** The output file is written to `<name>.part` and swapped in with
  `os.replace`, so a failed write no longer destroys the previous output.

### Fixed — engines and preprocessing (audit remediation PR5)

- **[14]** Despeckle builds one mask from the component areas instead of a
  full-image comparison per component; output is byte-identical.
- **[15]** VLM output is grounded in the pipeline. `GroundedEngine` wraps
  `VLMEngine` and `UnlimitedOCREngine` and drops blocks that Tesseract does not
  corroborate; if Tesseract fails the engine returns `Err`, never ungrounded
  blocks. A VLM reply with no `x1,y1,x2,y2|text` line is now an `Err` instead of
  full-page-box words. `VLMEngine.extract_guarded` and the `grounding_guard`
  constructor argument are removed (nothing called them).
- **[16]** Kraken returns `Err("kraken segmentation found no lines")` when
  segmentation finds nothing, instead of an empty `Ok`.
- `ModelManifest.verify` now runs when the ensemble root builds the Kraken
  engine; a listed model whose SHA-256 differs is refused (`ValueError`, exit 3).
  Models the manifest does not list are allowed.

### Fixed — evaluation and training (audit remediation PR4)
- Evaluation dropped every page where the model produced nothing from the mean,
  so a model that read 1 page of 10 scored a perfect CER of 0. An empty output
  now counts as CER 1.0 (that case scores 0.9).
- `TrainingOrchestrator` evaluated placeholder engines whose `extract()` raised
  `NotImplementedError`, so no candidate could ever be judged. It now takes an
  `engine_factory` (`Callable[[Path], IOCREngine]`, wired to `KrakenEngine` by
  `create_training_pipeline`) and evaluates the candidate and its parent
  (`parent_model.model_name` is its weights path) with the same real engine.
- Without an evaluation corpus training now refuses to start with an `Err`,
  instead of training against a no-op evaluator whose zero-sample report could
  never promote. `scripts/train_kraken.py` goes through `create_training_pipeline`
  and takes a required `--corpus` (and `--mlflow-uri`).
- `SampleSpecification.min_line_height` is enforced (a 3 px line is skipped).
  `min_confidence` is removed: a `Correction` carries no confidence to filter on.

### Fixed — suggestions apply to the right text (audit remediation PR3)
- A token suggestion used to replace the **whole line** when accepted: accepting
  `λέγει,` → `λέγη` on `Ὁ θεὸς λέγει,` left the line as `λέγη`. `Suggestion` now
  carries an optional `start`/`end` span and `apply_suggestion` /
  `apply_suggestions` (`domain/models.py`) are the one place it is applied, so
  several accepted suggestions on one line compose. The review UI uses them for
  single and batch accept. The replacement keeps the punctuation attached to the
  word.
- Findings with nothing to apply are flags (`reversible=False`, empty
  `suggestion_text`): the bare "not in lexicon" flag, dangling combining marks,
  multiple breathing/accent marks, and `unverified_hyphen_join` (it spans two
  lines). Accepting one used to overwrite the line with its own text.
- Review UI button keys were built from `(line_id, reason)`, so two token
  suggestions on one line crashed Streamlit with a duplicate widget id.
- Candidates for capital homoglyphs (`ΚAΙ` with a Latin `A`) can now fire: the
  confusion table was fed a lowercased token and its capital rows never matched.
- Abbreviations match whole tokens, not substrings: `εἴδε` no longer proposes
  `ἴδε` → `ὅρα`.
- `merge_suggestion` returns nothing for a line over `MAX_TOKENS` instead of a
  merge that silently dropped the tail.

### Fixed — circuit breaker (audit remediation PR2)
- `CircuitBreakerEngine` is now an explicit CLOSED / OPEN / HALF_OPEN state
  machine. It used to record the open time *before* the failing call, so a hung
  server whose call lasted `reset_timeout` (Unlimited-OCR: ten minutes) left the
  circuit already expired and every page paid the timeout again. The time is now
  taken after the call, and after the timeout exactly one probe is let through
  while other workers are refused until it settles.

### Fixed — page identity and lost pages (audit remediation PR1)
- Line ids are unique across the document (`p{page}-line-{n}`), set in one place
  (`page_scoped_id`). Engines number lines per page, so a review edit, a
  suggestion, a ground-truth crop or an ALTO `ID` on page 2 used to collide
  with page 1's.
- A page where every engine failed is reported as an `EngineError` failure
  instead of passing as a page of empty lines.
- One unreadable PDF page (or TIFF frame) is reported on that page; the pages
  after it are still read. A multi-page TIFF now yields one page per frame.
- `run()` is a fold over the same lazy path as `run_iteratively()`. With
  `--workers K` at most `2K` pages are in flight (it used to hold the whole
  book), `--max-pages` stops after about `N + 2K` pages, and the sequential
  path catches any per-page error, as the parallel one did.

### Removed
- The unused checkpoint/resume machinery: `IJobStore`, `infrastructure/jobs.py`
  (`InMemoryJobStore`, `SQLiteJobStore`, `RedisJobStore`), and the `job_store`,
  `checkpoint_every`, `job_id` and `resume_job_id` parameters. No caller ever
  passed a job id.

### Added
- Headless CLI (`omniocr run`, `omniocr doctor`) with a stable exit-code
  contract (0 ok / 1 pipeline failure / 2 usage / 3 environment) and a
  `--json` mode for scripted callers.
- `omniocr doctor` reports engine, language-pack, model, and — for Kraken —
  device availability, so a missing `grc` pack surfaces as a clear message
  instead of a silent test skip.
- Device selection is now project-wide in `infrastructure/device.py`, shared by
  the recognizer, the fine-tuner, and `omniocr doctor`. It picks CUDA, then
  MPS, then CPU, and degrades rather than failing if a GPU can't take the model
  or a page. `KetosTrainer` previously hardcoded `device="cpu"` — fine-tuning,
  the most GPU-sensitive step in the project, ran on CPU even on a GPU machine
  and nothing said why. The CUDA answer is `cuda:0`, never a bare `cuda`,
  because `kraken.ketos.util.to_ptl_device` splits on `:` and indexes `[1]`
  unconditionally.
- `omniocr doctor` reports the device at top level and explains a CPU answer
  when the cause is fixable — "no GPU in this machine" and "a GPU the installed
  torch wheel cannot address" are very different problems and only one is a
  one-command fix.
- `scripts/check_layering.py`, a CI gate enforcing the dependency rule
  mechanically: domain purity, inward dependencies, and no edition importing
  an adapter directly.
- Review UI can now commit reviewed lines to the corrections store, so the
  training pipeline finally has a data source. `review_line_to_correction` and
  `SqliteCorrectionStore` both already existed but nothing called them
  together — accepted corrections lived only in Streamlit session state and a
  JSON session file, and `TrainingOrchestrator` read an empty store. The logic
  lives in a testable `persist_reviewed_lines()`, not in the UI.
- `VLMEngine(max_edge_px=...)` downscales pages before sending, cutting image
  tokens ~67% (a 300 DPI A5 page goes from ~3,096 to ~1,032 tokens). See
  `docs/VLM_COST_OPTIMIZATION.md`.
- LICENSE (MIT), this CHANGELOG, CONTRIBUTING.md, SECURITY.md.

### Fixed — defects found by widening the CI gate to `editions/` and `scripts/`
CI linted `packages tests` and typed only `packages/omniocr/src`. The
composition roots and entry points users actually run were outside every gate.
Widening it surfaced 19 lint findings and 71 typing errors, including:
- **Cloud `POST /ocr/submit` failed whenever Celery was importable.** The app
  sets `task_serializer="json"` and the route enqueued raw `bytes` plus a live
  `Settings` dataclass — neither JSON-encodable — so the enqueue raised before
  the worker saw a job. The payload is now base64; the never-read
  `settings_json` parameter is gone from both editions.
- **A failed export was reported as `"completed"`.** Cloud substituted `b""`,
  wrote an empty `.md`, and returned success; the caller downloaded an empty
  file with no signal that anything had gone wrong.
- **`/ocr/status` returned an unrelated job's state**, picking
  `next(j["task_id"] for j in _jobs.values())` — an arbitrary other job.
- **The server's async path could never serve a result.** The worker returned
  bytes into RQ's result backend, nothing moved them to disk, and
  `/ocr/result` read `results/{job_id}.md`, so every queued job 404'd.
- **The review UI shared one module global for two page types.** Streamlit runs
  the script top to bottom, so `page` was both the pipeline's `DocumentPage`
  and the review pane's `ReviewPage` (`OCRLine.id` vs `ReviewLine.line_id`),
  and it was bound only inside a range check that everything below ignored.

### Fixed — the `--json` contract, which the CLI documented but did not honor
- Log lines went to **stdout**, ahead of the payload: nothing called
  `configure_logging`, so structlog fell back to its default `PrintLogger`.
  `omniocr run --json | jq` failed on the first `page_completed` line.
- The payload was **not UTF-8**. `print()` encodes through the console
  codepage — cp1253 on a Greek Windows install, this project's target
  platform — so `json.loads(stdout.decode("utf-8"))` raised
  `invalid continuation byte`. It is now written to `sys.stdout.buffer`.
- Fixing the above exposed the opposite defect: `configure_logging` routed
  structlog through stdlib logging but **never installed a handler**, so every
  edition that called it had been logging into a void.

### Fixed — lexicon lookups missed on essentially every token
Tokens were compared byte-for-byte against NFC word lists, so a decomposed
page flagged *every word on it* as "not in lexicon", and `θεοτόκος,` missed on
its comma. `SetLexicon` now normalizes both sides; only the lookup is
normalized, so suggestions still report the original token verbatim.

### Changed
- **Kraken recognition, previously completely broken, now works.** It fed a
  grayscale page to a segmenter requiring a bi-level image and raised
  `Image is not bi-level` on every call — the documented "accuracy driver"
  had never produced a character. Both Kraken entry points now share one
  binarization helper.
- All three editions (desktop, server, cloud) now compose the pipeline
  through `omniocr.composition` instead of hand-wiring adapters. This closed
  four bugs that only existed because of the hand-wiring: the desktop UI ran
  with no recognition engine in its default path; with VLM enabled it used
  the VLM unaudited with nothing box-grounded to reconcile against; both
  server and cloud constructed Kraken with an empty model path; the server
  passed its app name as the Tesseract language.
- `PromotedModel` now carries the checkpoint it was promoted for, and the
  router resolves it through an `engine_factory`. Previously the router
  resolved only the engine *family*, so a promoted fine-tune silently routed
  to the parent, un-fine-tuned weights — every training run was a no-op
  downstream.
- `Result` is a union alias (`Ok[T,E] | Err[T,E]`) instead of a base class,
  so `isinstance` narrowing actually works. This was the root cause of six
  `hasattr(x, "value")` workarounds scattered across the training
  orchestrator, one of which could silently substitute a zeroed evaluation
  report and promote a model against fabricated metrics.
- Pipeline checkpointing batches (default every 25 pages) instead of
  re-serializing the entire accumulated document after every page — the
  previous behavior was O(n²) I/O, worst exactly on the multi-hundred-page
  books this project targets.
- `run_iteratively()` now actually streams. It previously materialized the
  full page list before processing any of them, defeating the point of a
  page-streaming ingest on a large PDF.
- `mypy --strict` runs without `--follow-imports=skip`, so cross-module type
  agreement is actually checked, not just each module in isolation.
- `pyproject.toml` now declares `license = "MIT"` (PEP 639 SPDX expression)
  with `license-files = ["LICENSE"]`.

### Fixed
- All CI gates green: `ruff check`, `ruff format --check`, `mypy --strict`,
  `bandit`, license isolation, and the new layering gate.
- Five bandit findings were false positives (argv-list subprocess, an XML
  *writer*, not a parser) and are annotated with the reason; the one real
  finding — an unvalidated `api_url` scheme reaching `urllib.request.urlopen`
  — is fixed by validating the scheme at construction.
- Generated artifacts (`.coverage`, `.reasonix/`, `*.egg-info/`) were tracked
  despite being gitignored, so every test run dirtied the working tree.
  Untracked (files remain on disk and regenerate).

### Removed
- `editions/legacy-{desktop,server,cloud}` — unreferenced trees predating
  the current composition roots.
- Root `omniocr/__init__.py`, a `pkgutil.extend_path` bridge into
  `packages/omniocr/src/omniocr`. Redundant with the package's own
  `package-dir` configuration once installed, and a real import-shadowing
  risk alongside it.
- `create_desktop_pipeline()` — zero callers, and it had the same
  no-router defect that was just fixed in the desktop UI itself. An unused
  factory with the most inviting name in the package was a trap, not an API.

### Known gaps (tracked, not yet closed)
- The accuracy regression corpus is still substantially synthetic (PIL
  renders of Arial), so Kraken-vs-Tesseract CER claims are not yet
  evidence-backed on real printed Greek. See `implementation_plan.md` F-2.
- The 339 MB target document has never been processed end to end; streaming,
  memory, and resume behavior are validated by unit tests but not by a real
  run. See F-3.
- No metrics export (`prometheus-client`); the `IEventBus` seam exists but is
  unwired. See E-3.
- `prototype/ocr.py` (the original Streamlit prototype) is retained pending
  a deliberate parity check against the current CLI/ensemble pipeline — not
  yet confirmed superseded on every dimension the plan requires.
- `review_ui.py` still has no view-model split (~600 lines). The corrections
  wiring above deliberately put its logic in `infrastructure/review.py` so it
  is testable, but the UI file itself is unrefactored — see E-5 in
  `implementation_plan.md`.
- Whether `max_edge_px=1400` is the right default is unmeasured. It was chosen
  for legibility headroom; calibrate against the grounded/ungrounded ratio from
  `extract_guarded` once an API key is available.

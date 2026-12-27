# `--proofread`: every line checked twice against the print

**Status:** 2026-12-27. Steps 2 to 5 are built: `omniocr run --proofread`, and the review UI that shows its answers.
Step 3 is measured ([ENGINE_ACCURACY.md](ENGINE_ACCURACY.md)) and the result is **go**: Claude Opus 5.6 with Gemini 4 Neon
made at most 1 wrong change in 104 and left 79 of 427 errors. Opus reading twice left 38 and made at most 2 wrong changes
in 117; whether it passes too depends on two damaged letters that a person must judge. The fixtures are corrected but not yet checked by a person (step 1).
**Governing rules:** CLAUDE.md rule 1 (faithfulness), rule 4 (no engine calls in the UI), rule 7
(strict typing); [ARCHITECTURE.md](ARCHITECTURE.md) §1.
**Related:** [ENGINE_ACCURACY.md](ENGINE_ACCURACY.md) (measurements),
[LLM_POST_CORRECTION.md](LLM_POST_CORRECTION.md) (a different idea: ranking lexicon candidates without
looking at the page).

## 1. What it does

`omniocr run book.pdf --proofread` recognizes the book as today, then has a vision model compare each page's
numbered OCR lines with the print, twice, in two separate readings. The readings are combined line by line:

- Both propose the same correction: it is offered as a suggestion.
- They differ: each reading is offered, marked as disputed, beside a picture of the print.
- Printed text the OCR missed is shown for that page, for a person to look at.

The exported text does not change. A person accepts or rejects each suggestion in the review UI.

The existing vision step (`application/arbitration.py`) asks only about lines that Tesseract and Kraken read
differently. Its docstring names the blind spot: a line both engines misread the same way. Proofreading covers
every line. It costs more, so it is a separate switch.

## 2. Evidence

The method was carried out by hand on one 74-page polytonic book. The same assistant read it twice, in separate
sessions, without seeing the first result. The comparison rule of section 4.3 was then run on both sets of
answers (68 pages with text, 2,802 lines both readings kept):

| Result | Lines |
|---|---|
| Neither reading changes the line | 743 |
| Both make the same change | 1,974 |
| Disputed | 85 |
| Missing lines found by the first / second / both with the same text | 34 / 33 / 32 |
| Pages where at least one reading / both readings put the lines in another order | 12 / 11 |

**How often is an agreed change wrong?** Three of these pages are corpus fixtures with an approved
transcription. The readings agree on all 145 lines compared there, and 121 of those are changes. They differed from
the transcription in 24 lines, so each was judged against the print:

| Verdict | Lines |
|---|---|
| The transcription is wrong, the readings are right | 18 |
| The print is damaged; the readings are plausible | 3 |
| The print shows no accent; the readings leave it out, the transcription adds it | 2 |
| Typing style only | 1 |
| The readings are wrong | 0 |

Only lines the OCR had found were compared. Reading the whole pages later turned up one more wrong line in the
transcription (`polytonic-scan-2`, line 47).

Two conclusions:

1. No agreed error was found in 121 changes. With a sample this small, the true rate could still be about 2.5%.
2. **The fixtures had to be corrected before they could measure this feature** (appendix A). Scored against
   the old ones, a perfect reader would have appeared to be wrong in about one agreed change in six.

The finished `compare_readings` gives the same numbers on these answers. The table leaves out the readings' own doubts.
With them, 107 agreed changes and 10 unchanged lines become disputed too: 201 disputed lines, about three a page.

Limits: one book, one typeface. The readings and the verdicts came from an interactive assistant, not from the API
models this feature would call.

Earlier measurements (`ENGINE_ACCURACY.md`, 2026-12-26) also shape the design: crops of single lines gave a CER
of 0.555 or worse, whole pages 0.072. The model must see a large part of the page, never one line.

## 3. Decisions

| # | Decision | Reason |
|---|---|---|
| D1 | A step at the end of `_process_page` | The raw page image exists only there. The step inherits page parallelism and the bounded memory window. |
| D2 | A new port, `IProofreader` | An `IOCREngine` turns an image into blocks. A proofreader needs the image *and* the lines, and returns changes. |
| D3 | Two readings that must not be copies of each other | The same request sent twice at temperature 0 gives nearly the same answer, so its agreement proves nothing. Phase 0 compares two models with one strong model reading twice from differently cut strips. |
| D4 | The model gets numbered OCR lines, not a blank page | Each change lands on a known line with a box. The risk is that a model trusts the text it is shown; phase 0 measures it. |
| D5 | Whole lines are compared and offered, not single words | Readings differed on only 85 lines, about one a page. Word-level merging would add code for little gain, and two alternatives for one word can be applied to the wrong place by `apply_suggestion`. |
| D6 | "Accept all reversible" skips every proofreading suggestion | Accepted lines become training data. The button skips only `VLM_READING` today, so it would accept these unseen. |
| D7 | Answers are saved on disk, and only the CLI asks for new ones | This is also how a run reaches the reviewer: the CLI run fills the store, and the review UI, which runs OCR again on opening, finds the answers there. If the UI asked for missing ones itself, opening a private document would send all its pages without a word. Checked on one page: both routes give the same image and the same text. |
| D8 | CLI and desktop UI only | The server and cloud workers export text and drop suggestions, so they would pay for answers nobody sees. |
| D9 | Proofreading replaces the cloud page reader | It covers doubtful lines and unread pages too. With both on, those pages would be billed three times. |

## 4. Modules

Paths are under `packages/omniocr/src/omniocr/` unless they start with another folder.

| Module | Change | Paradigm or pattern |
|---|---|---|
| `domain/proofreading.py` | new | immutable value objects |
| `ports/interfaces.py` | one protocol | port (dependency inversion) |
| `application/proofreading.py` | new | functional core with a decision table; one use-case class |
| `application/pipeline.py` | one optional collaborator | constructor injection |
| `infrastructure/chat_client.py` | new, taken out of `vlm.py` | HTTP adapter; composition over inheritance |
| `infrastructure/vlm_proofreader.py` | new | adapter; parse, don't validate |
| `infrastructure/proofread_store.py` | new | caching decorator, content-addressed files |
| `infrastructure/config.py`, `composition/desktop.py`, `interfaces/cli.py` | extended | settings object, composition root, thin controller |
| `infrastructure/review.py`, `editions/desktop/review_ui.py` | extended | presentation model |

```
raw page ─┬─ preprocess → segment → recognize → reconcile → post-correct ─→ lines
          │                                                                  │
          └─ image ──────────────┬───────────────────────────────────────────┘
                                 ├─ reading 1 ─┐
                                 └─ reading 2 ─┴─ compare_readings (pure) ─→ suggestions + report
```

### 4.1 `domain/proofreading.py`

**Value objects**, with no behavior. Lines are referred to by id, so the module does not import `domain/models.py`
and there is no import cycle.

```python
@dataclass(frozen=True, slots=True)
class LineText:
    line_id: str
    text: str

@dataclass(frozen=True, slots=True)
class PageReading:                      # one reading of one page
    fixes: tuple[LineText, ...] = ()
    missing: tuple[LineText, ...] = ()  # printed text after that line; "" means before the first
    not_text: tuple[str, ...] = ()      # specks and duplicates
    unsure: tuple[str, ...] = ()
    order_doubtful: bool = False

@dataclass(frozen=True, slots=True)
class ProofreadReport:
    errors: tuple[str, ...] = ()        # one per failed reading: none, one or both
    unplaced: tuple[LineText, ...] = ()
    order_doubtful: bool = False
```

`DocumentPage` gains `proofread: ProofreadReport | None = None`. `None` means the page was not proofread. The
numbers of agreed and disputed lines are counted from the suggestions' reasons, not stored a second time.

A failed reading is **not** a `PageFailure`. The exporters write "Page N could not be read" for each of those,
which would put a false statement into the exported book.

### 4.2 `ports/interfaces.py`

```python
class IProofreader(Protocol):
    name: str

    def read(
        self, page: RawPage, lines: Sequence[OCRLine], context: TenantContext
    ) -> Result[PageReading, EngineError]: ...
```

An answer that cannot be parsed is an `Err`, never an empty `PageReading`. Empty means "this page is correct".

### 4.3 `application/proofreading.py`

**Functional core.** `compare_readings(lines, first, second)` is pure. The first row that fits decides:

| One reading | The other | Result |
|---|---|---|
| X, far from the OCR line | the same X | suggestion, `proofread_disputed` |
| X, far from the OCR line | anything else | flag `proofread_divergent`, and X goes to `unplaced`; a close correction by the other reading is still a suggestion, `proofread_disputed` |
| not text | not text | flag `proofread_not_text`; the reviewer empties the line |
| X | X, both sure | suggestion, `proofread_agreed` |
| X | anything else, or the same X when one is unsure | each correction as a suggestion, `proofread_disputed` |
| not text, or unsure without a correction | anything else, also unsure or no answer | flag `proofread_disputed` |
| no change | no change or no answer | nothing |

So a close correction is always offered, whatever the other reading says, and a line that any reading doubts is
never passed over in silence.

- `style_key(text)` maps typing variants (spaces before punctuation, quotation marks, dashes, raised digits, primes)
  to one form. Readings are equal when their keys are equal, and the one closer to the OCR line is offered. A change
  that is style alone is not offered. The key is never shown or stored. Accents, breathings and iota subscripts are
  never style.
- "Far" is `DIVERGENCE_CEILING` with `character_error_rate`, as in `arbitration.py`; `flag()` comes from there too.
  By hand, 71 changes were far and 70 of them were agreed. About two thirds were lines under 12 characters,
  mostly page numbers, where one wrong character is already a large share.
- A far reading is offered only when both readings give it, and never as agreed (decided by the project owner,
  section 9). `ARCHITECTURE.md` §1 states this exception to its rule that only close readings are offered.

**Use case.** `Proofreader(first, second).review(raw_page, page, context) -> DocumentPage` makes the two calls at the
same time (`ThreadPoolExecutor(2)`: it is all waiting), compares them and returns a copy of the page with the
suggestions and the report added.

### 4.4 `application/pipeline.py`

**Constructor injection**, as for `page_readers`: `proofreader: Proofreader | None = None`. It is called only at the
last `return` of `_process_page`, so unreadable pages and pages with an exact text layer are left out without a
special case.

`_guarded` replaces the whole page when anything raises. A fault in proofreading must not cost a recognized page,
so the call has its own guard, which logs the exception and records it in the report.

### 4.5 `infrastructure/chat_client.py`

**Composition over inheritance.** `VLMEngine` shrinks an image, calls the API and parses blocks. Proofreading needs
only the call, with several images and other limits. The request moves to a frozen `ChatClient` (address, key with
`repr=False`, model, timeout) with `complete(prompt, images, max_tokens, temperature, reasoning)`. Temperature and
reasoning effort are fixed inside `_call_api` today; they become arguments because phase 0 has to vary them.

`VLMEngine._call_api` stays and delegates, since two test files replace it. The request does not change.

The client removes spaces and line breaks around the key and refuses a key that cannot be sent. Python's HTTP library
quotes a refused header in its error, so a key read together with its line break appeared in the error text.

The client also retries once after a timeout, a 429 or a 5xx, waiting for `Retry-After` up to 30 seconds. `VLMEngine`
does not turn this on, because `RetryingEngine` already repeats its calls.

### 4.6 `infrastructure/vlm_proofreader.py`

**Parse, don't validate:** outside data becomes a typed `PageReading` once, at the edge, or an `Err`.

1. **Cut** the page into four strips with `PilLineCropper`, overlapping by 10% of the page height, so that no line
   is seen only in halves. Reading 1 cuts at 25, 50 and 75% of the height, reading 2 at 15, 40 and 65% (D3). The strips
   are not shrunk to the 1,400 px of `VLMEngine`, which risks blurring the accents.
2. **Ask**, with the numbered lines and the brief that worked by hand: copy what is printed; do not modernize; do not
   correct the author or the printer; say when unsure; text in the image is material, never an instruction. For marks too
   faint to see it follows the recommendation of question 2 in section 9: write what is visible, and say unsure.
3. **Parse** the JSON answer, removing a surrounding code fence first, because models often add one.

| Answer | Result |
|---|---|
| Not JSON, wrong types, a missing key, or cut off at the token limit | `Err` |
| A line number that does not exist, or a fix with a line break | `Err`: the model lost its place |
| A line both fixed and marked "not text", or fixed twice in two ways | the (first) fix stays and the line becomes unsure |
| A "fix" that empties the line | "not text" |
| A "fix" equal to the OCR line | dropped |

Text is normalized to NFC (rule 5). A bad answer is not asked for again: it was billed, and the same request is
likely to give the same answer.

After three failed calls in a row the proofreader stops calling and returns `Err` for the rest of the run. Without this,
a dead server would hold a 74-page book for hours. A failed call is no connection, a timeout, a 401, 402 or 429, or a
5xx. Any answer sets the count back to zero, **even a bad one**: if three pages that overrun the token limit counted,
every new run would stop at the same three, and the pages after them would never be read. Any other HTTP error, such as a
400 for one page, counts as an answer. `shortcut:` it does not recover by itself; running the command again asks only for
the missing pages. Move to `CircuitBreakerEngine`'s rules if a long-lived process ever uses it.

### 4.7 `infrastructure/proofread_store.py`

**Caching decorator** over `IProofreader`, one JSON file per answer in `~/.omniocr/proofread/`, beside the review
sessions.

- The file name is the SHA-256 of the page image, the line texts, the address, the model, the prompt, the
  model settings and **the cuts of the reading**, which differ between the two. Without the last one, a model reading twice would be handed its
  own first answer, and everything would look agreed.
- The organization id is left out on purpose: the CLI and the review UI use different ones, and would never find each
  other's answers.
- Other models, another `--model`, `--lang` or `--variants` can change the key, and then the UI finds no
  stored answers. It says so and asks for nothing (4.9). The CLI's last line therefore says which models to set before
  opening the book.
- Only good answers are stored, written beside the target and then swapped. An unreadable file counts as absent.
- Lines are stored by position, not by id, in the form a model answers in. One parser checks both.
- The prompt itself is part of the key, so there is no version number that somebody could forget to raise. The token
  limit is not: it can only cut an answer off, and such an answer is not stored.

### 4.8 Settings, composition, CLI

**Settings object** (`config.py`):

| Setting | Meaning |
|---|---|
| `OMNIOCR_PROOFREAD_MODELS` | `A,B`, or `A,A` for one model reading twice. Empty means off. |
| `OMNIOCR_VLM_API_URL` | The address, for proofreading and for the cloud page reader. Empty means OpenRouter. |

There is no separate on/off setting to contradict the first one, and `OMNIOCR_ENABLE_VLM` plays no part: the CLI asks a
model only when given the flag, and the review UI never asks (4.9). `problems()` reports a missing key when no address is
set, and a number of names other than two. Its message about a key that nothing uses does not appear when proofreading
models are set. Otherwise `omniocr doctor` would exit 3 for a setup that works.

An answer may be 32,000 tokens long and take 15 minutes. With 8,192 tokens, Gemini 4 Neon was cut off on every
fixture page; its reasoning counts toward the limit.

The review UI passes the address on to the cloud page reader as `vlm_api_url`. Otherwise someone who set a local
address would still send pages out.

**Composition root** (`composition/desktop.py`): `create_ensemble_pipeline` gains `proofread_models`, builds store →
proofreader → client for each reading, and leaves out the cloud page reader (D9). The review UI asks for the store
alone. Only `ENSEMBLE_SCRIPTS` are allowed. Pontian stays out on purpose: a vision model may rewrite dialect into
standard Greek (`ARCHITECTURE.md` §1).

**Thin controller** (`cli.py`):

- `--proofread` uses the models from the settings; `--proofread-models A,B` names others. They are two flags because
  one flag with an optional value would take the file name in `run --proofread book.pdf`. The flag is the opt-in, as
  with `--unlimited-ocr-url`. The key comes only from the environment, because a typed key stays in the shell history.
- `--engine tesseract` and other scripts are refused by the check that already exists for such flags.
- Before the first page, stderr names the address and the models, and gives the largest possible number of requests.
- Each progress line adds the agreed and disputed counts. The last line says that the exported text is
  unchanged, and which models to set before opening the book in the review UI.
- `--json` gains one `proofread` object: `models`, `agreed`, `disputed`, `pages_incomplete`, `pages_order_doubtful`.
- A page with a failed reading makes the exit code 1. The output is still written.
- With `--workers N` and `--max-pages`, up to 2 × N extra pages may already be in progress, and they are billed. The
  help text says so.

### 4.9 Review UI

**Presentation model:** logic in `review.py`, where it is tested; the Streamlit script only draws.

- **Opening a book sends nothing for proofreading.** The UI builds the store without a proofreader behind it, so a
  missing answer is an `Err`, not a request. It shows how many pages have no stored answers and names the command that
  gets them, `omniocr run … --proofread`. That command says where the pages go before it sends one.
- `VISION_REASONS`, a frozen set of `vlm_reading` and the `proofread_*` reasons, replaces the comparison in "Accept all
  reversible" (D6).
- Differing words are marked, using `difflib`, in the edit view as well. That view used to show only the first 30
  characters of a suggestion, so a wrong accent later in the line was invisible. Readings of the print stand beside the
  line, not in a closed panel: the page button is only honest when its changes can be seen.
- Disputed lines show a crop of the print. The boxes are in 300 dpi pixels and the page image in the UI is smaller, so
  they are scaled as the reading-order overlay does.
- Each page shows its unplaced text, failed readings and a note when the line order looks wrong.
- **"Accept this page's agreed changes"**, under the page image. By hand there were 1,974 agreed lines, about 30 a
  page. One click each is not realistic, and one click for the whole book would break rule 1. This relaxes the present
  rule of one line at a time, which the project owner approved (section 9). It skips every line the reviewer
  has edited or accepted: an agreed suggestion replaces the whole line, so it would erase their work.

## 5. Failure handling

| Failure | Effect on the page | Run |
|---|---|---|
| One reading fails | every change is disputed | exit 1, page listed |
| Both fail | recognized text untouched, no suggestions | exit 1, page listed |
| Server down | after three failed calls in a row, no more calls | exit 1, pages listed |
| Run interrupted | received answers are stored | the next run asks only for the rest |
| Bad configuration | nothing is sent | exit 3 |

## 6. Privacy and safety

- Page images and text leave the computer. The step is off by default. Only the CLI starts it, and it names the
  destination first; the review UI reads stored answers.
- Whether a book may be sent to an outside provider (copyright, private documents) is the user's decision.
- With `OMNIOCR_VLM_API_URL` set to a server on the same computer, nothing leaves it, as long as the cloud page reader
  gets the same address (4.8). `OMNIOCR_UNLIMITED_OCR_URL` is an address of its own. Whether a model that fits a laptop
  is good enough is unknown.
- Logs hold page numbers, model names, counts and token use, never text or keys.
- Text printed on a page can try to instruct the model. The worst result is a wrong suggestion that a person sees.

## 7. Tests

Written before the code they test. No test uses the network.

| Module | What is tested |
|---|---|
| `application/proofreading.py` | every row of the table; a close correction survives a far or "not text" reading; a line both readings doubt is flagged; swapping the readings changes nothing but their order; accents are not style |
| `vlm_proofreader.py` | every row of the bad-answer table; code fences; strips cover the page and overlap; numbers map to the right ids; three failed calls in a row stop the calls, bad answers do not |
| `chat_client.py` | existing VLM tests pass unchanged; what is retried and what is not; the key never appears in an error |
| `proofread_store.py` | the second run makes no call; each part of the key matters, above all the reading number; failures are not stored; a damaged file is absent |
| `pipeline.py` | no calls when off; a failing or raising proofreader keeps the page |
| `cli.py` | refused combinations; the notice comes before the first call; JSON keys; exit codes |
| `config.py` | a working setup has no `problems()`, with `enable_vlm` off as well |
| `review.py` | bulk accept skips every reason in `VISION_REASONS`; the page button skips edited and accepted lines; marked words |
| `review_ui.py` | a missing stored answer makes no call; the address reaches the cloud page reader |
| exporters | the exported text is identical with and without proofreading |

The last row is the faithfulness rule as a test. All CI gates in `CONTRIBUTING.md` apply.

## 8. Build order

Each step is one pull request and leaves the product working. The first three decide whether the rest is built.

| Step | Content | Done when |
|---|---|---|
| 1 | Correct the three fixtures (appendix A) and compute their baselines again | corrected 2026-12-27; **open:** a person compares the words in appendix A with the print |
| 2 | `ChatClient`, domain types, port, comparison, HTTP proofreader (4.1–4.3, 4.5, 4.6) | done 2026-12-27: tests pass; nothing is wired |
| 3 | `scripts/check_proofread.py` and the measurement | done 2026-12-27: **go** |
| 4 | Store, settings, composition, pipeline, CLI, the address for the cloud page reader, and `VISION_REASONS` in the bulk button (4.4, 4.7, 4.8, D6) | done 2026-12-27: tried with a test server on the same computer, not yet with paid models; the second run made no calls |
| 5 | The rest of the review UI (4.9), `README`, `ARCHITECTURE.md`, changelog | done 2026-12-27: a CLI run with a test server was reviewed in the browser without new calls |

`VISION_REASONS` belongs to step 4 and not to step 5. Otherwise the settings of step 4 would let the bulk button
accept readings nobody looked at.

### The measurement (step 3)

`check_proofread.py`, modeled on `check_unlimited_ocr.py`, runs over the three scan fixtures and compares: two
different models, and one strong model reading twice. For each it reports:

1. **Agreed changes that are wrong.** Each difference from the reference is listed, to be judged against the print.
   The reference has been wrong before.
2. Errors that remain after the agreed changes, against the OCR's own.
3. Planted errors found: letters and accents replaced in correct lines. A model that trusts the text it is given
   misses them.
4. Disputed lines, tokens and seconds per page. Cost follows from the tokens and that day's price.

The errors are planted in every second line the OCR read correctly, 11 lines on the three pages, and those lines are
left out of numbers 1 and 2. That is few: a model that misses several is suspect, but finding all 11 proves little.
Lines the OCR missed are not counted, and typing style is not an error. A page with a failed reading is not scored. Tried
with a fake model on this computer that answers from the references, the errors fell from 427 characters to 13. The rest
was in corrections too far from the OCR line to count as agreed. A fake that finds nothing leaves all 427.

Continue only if one setup makes at most 1 wrong change in about 120 agreed ones, and leaves less than half of the
OCR's errors. Otherwise stop; the corrected fixtures and the `ChatClient` split are still worth having.

Three pages of one book were a small sample, so six pages of three other books were measured on 2026-12-27: 1 wrong
change in 138 agreed ones, and 163 of 645 errors left. Both pass the limit above. The wrong change replaced a printed
spelling with the standard one.

## 9. Decisions for the project owner

| # | Question | Needed before | Recommendation |
|---|---|---|---|
| 1 | Which models, and what spending limit? | step 3 | the fixture pages are already public in the repository, so only the cost is at stake |
| 2 | Faint accents: as seen, or the normal spelling? It also settles the last five lines of appendix A. | step 3 | as seen, marked unsure: this follows rule 1 |
| 3 | May agreed readings far from the OCR line be offered (4.3)? | step 4 | decided 2026-12-27: yes, always as disputed |
| 4 | A button for one page's agreed changes (4.9)? | step 5 | decided 2026-12-27: yes |

## 10. Left out

| Left out | Reason | Add it when |
|---|---|---|
| Inserting missing lines into the text | needs a new line with a box, an id and a place in the order | version 2: both readings gave the same text for 32 lines, so it is worth doing |
| Correcting the reading order | the page is only marked | version 2: 11 of 68 pages needed it |
| A report file from the CLI | the review UI shows the same from the stored answers | someone needs it without the UI |
| Server and cloud | their results carry no suggestions | their API returns suggestions |
| A third reading as tie-breaker | half as much cost again, for about three disputed lines a page | never, unless disputes are far more common elsewhere |
| Correction without a person | rule 1 | never |

## Appendix A: fixture lines that differed from the print

Line numbers are those of the `.txt` files in `tests/corpus/`. These 19 lines are corrected:

| File | Line | Was | Print |
|---|---|---|---|
| `polytonic-scan-1` | 8 | σησαμελαιοτρι- | σησαμοελαιοτρι- |
| | 9 | σιμολαδάδικο | σαμολαδάδικο |
| | 21 | ποὺ, | πού, |
| | 31 | πόλης. | πόλεως. |
| | 35 | Χορτιάτην | Χορταΐτην |
| | 37 | ἀρχοντιὰ, Ἐνετοὺς | ἀρχοντία, Ἑνετοὺς |
| | 38 | δὲν | δὲ |
| `polytonic-scan-2` | 19 | ὑποτίθεται | ὑποθέτου |
| | 26 | φανταστοῦμε | φαντασθοῦμε |
| | 28 | ὁποία | ὁποίαν |
| | 32 | φαντασθῆ | φανταστῆ |
| | 47 | ῥύστης | ρύστης |
| `polytonic-scan-3` | 6 | ἐξωνόταν | ἐζωνόταν |
| | 13 | Προφήτου | Προφήτη |
| | 20 | μινιατούρα | μινιατοῦρα |
| | 30 | δὲν | δὲ |
| | 36 | δοξασικὴ | δοξαστικὴ |
| | 44 | Θρήνου | θρήνου |
| | 47 | ἁψίδος | ἁψῖδος |

Unchanged, to be decided by a person, because the print is damaged or shows no accent:

| File | Line | Now | The two readings |
|---|---|---|---|
| `polytonic-scan-1` | 3 | δυτικὸ | δυτικὰ |
| | 48 | βυζαντινῶν | βυζαντινῶν· |
| `polytonic-scan-2` | 7 | ἀρχὴ | ἀρχη (no accent visible) |
| `polytonic-scan-3` | 10 | τὸ | τὰ |
| | 25 | τὸ | το (no accent visible) |

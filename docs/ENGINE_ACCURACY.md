# Engine accuracy on real printed Greek

**Status:** first measurement of this project's engines against a real page.
**Date:** 2026-08-07
**Page:** `PDFs for OCR/Πολυχρονιάδης Δεδούσης 2.0.pdf`, page 31 (0-indexed 30),
rendered at 200 DPI — a mid-20th-century Greek book on the Byzantine monuments
of Thessaloniki, set in a Didot-style Greek face with polytonic orthography.

Until now every accuracy number in this repository came from
`tests/corpus/*.png`, which are PIL renders of Arial (`implementation_plan.md`
F-2). Those measure a font round-trip, not recognition. This document is the
first evidence about the material the project actually targets.

## Results

Character error rate, lower is better. Each ground-truth line is scored
against the engine line that matches it best, so line-alignment is not a
confound.

| Engine / model | CER | Notes |
|---|---|---|
| **kraken `greek-german_serifs_bsb10234118`** | **0.038** | manifest default until 2026-12-30 |
| tesseract `grc` | 0.056 | |
| kraken `greek-german_serifs_sophokle1v3soph` | 0.147 | |
| kraken `greek-english_porson_sophoclesplaysa05campgoog` | 0.264 | was the default, by filename |

### What this changes

1. **`CLAUDE.md` rule 2 holds — conditionally.** Kraken *is* the accuracy
   driver for this material, but only with a model whose training typeface
   matches the page. With the wrong model it is 4.7x worse than Tesseract.
   The rule should be read as "Kraken with an appropriate model", not
   "Kraken".

2. **Model choice dominates engine choice.** The spread across three Kraken
   models (0.038 → 0.264, a factor of 7) is far wider than the gap between
   the best Kraken model and Tesseract (0.038 → 0.056). Picking the model is
   the higher-leverage decision.

3. **The default was chosen by `sorted()`.** `_resolve_model` used
   `sorted(glob("models/*.mlmodel"))[0]`, so the alphabetically first
   filename won — and it was the worst of the three. The manifest now carries
   an explicit `"default": true`, and `ModelManifest.default_for()` reads it.

### Why `porson` is the worst

All three are genuine Greek models from the Ciaconna family (arXiv
2110.06817). The differences are typographic, not linguistic:

- `porson` is trained on the Porson Greek typeface used in 18th–19th century
  English classical editions. It is also a *Greek-English* model, so Latin
  letters are in its codec — which is why its failures are systematically
  Latin substitutions for visually similar Greek: `cynμαrίζsrαι` for
  `σχηματίζεται` (σ→c, χ→y, τ→r, ε→s), `sivαι` for `εἶναι`.
- The `german_serifs` models are trained on 19th century German-edition Greek,
  a serif face much closer to this book's Didot-style setting.

## Ground truth

Hand-transcribed by eye from a 400–700 DPI render, not copied from any
engine's output. Diplomatic: `μικροσκωπικοῦ` keeps the book's own ω (the
standard spelling is `μικροσκοπικοῦ`).

```
λου του, ὅπου σχηματίζεται ἕνα εἶδος μικροσκωπικοῦ ὀροπεδίου καὶ ἁπλώ-
νουμε εὐχάριστα τὸ βλέμμα μας ἐπάνω ἀπὸ τὴν θάλασσαν τῶν οἰκοδομῶν
μέχρι τὴν ἁλίκτυπο παραλία.
ΑΓΙΑ ΣΟΦΙΑ
Ἡ νέα ἐξόρμηση στὴν περιήγησή μας ἀρχίζει ἀπὸ τὸ μεγάλο ναὸ τῆς
```

The face prints the kappa- and theta-symbol variants (ϰ, ϑ); both engines emit
the standard letters. CER is reported with those folded, so the comparison is
about recognition rather than about which codepoint a font uses. Folding
changed the numbers by ≤0.003.

## Limitations — read before citing these numbers

- **Five lines, one page, one book.** This is enough to show that model
  selection was wrong and to justify a default. It is not a benchmark. F-2 in
  `implementation_plan.md` (a real corpus with per-variety ground truth)
  remains open, and these numbers must not be presented as closing it.
- **Nothing here covers ancient, Byzantine, or Pontian material.** The page is
  modern Greek prose in polytonic orthography. A different default may well be
  right for critical editions in Porson type — which is, after all, what
  `porson` was trained for.
- **Tesseract's number is sensitive to line composition.** A first attempt
  grouped its word boxes with an ad-hoc row heuristic and produced 0.298; run
  through the pipeline's own `_assign_blocks`, the same output scores 0.056.
  The engine did not change, the line assembly did. Any future comparison must
  put both engines through the real pipeline path.

## Update, 2026-09-03: three scan-tier fixtures

The corpus now holds three real pages from the same book with human-reviewed
diplomatic transcriptions (`polytonic-scan-1/2/3`, pages 21, 35 and 49,
rendered at 300 DPI). They are the first fixtures the accuracy gates may
legitimately compute baselines from — the four Arial renders are marked
`synthetic` in `tests/corpus/PROVENANCE.json` and are excluded from any
accuracy claim.

| Fixture | Kraken CER | Tesseract CER | Kraken WER | Tesseract WER |
|---|---|---|---|---|
| `polytonic-scan-1` | **0.1066** | 0.1366 | **0.2610** | 0.4364 |
| `polytonic-scan-2` | 0.1940 | **0.1854** | **0.4509** | 0.4799 |
| `polytonic-scan-3` | **0.0780** | 0.1065 | **0.2562** | 0.4194 |
| **mean** | **0.1262** | 0.1428 | **0.3227** | 0.4452 |

Kraken is the manifest default of that time, `greek-german_serifs_bsb10234118`; Tesseract is
`grc`. Both were run through the pipeline path, per the limitation noted above.

### What this changes

1. **Rule 2 survives contact with a second measurement, and gets narrower.**
   Kraken wins the corpus on CER and wins every page on WER, by a wide margin
   (0.32 against 0.45). But it *loses* `polytonic-scan-2` on CER. The gate in
   `tests/test_engine_accuracy.py` is therefore an aggregate over the scan
   tier, not a per-page assertion — excluding the page that disagrees would
   make the suite assert what we wish were true.

2. **The 0.038 headline does not generalize.** Measured on three further
   pages, the same model scores 0.078–0.194. Two confounds are unresolved and
   should not be papered over: the 0.038 page was rendered at a higher DPI
   than these three, and it was a single page of clean body prose whereas
   `scan-2` carries a two-column hymn quotation. The honest summary is that
   this model reads this book at roughly **0.08–0.19 CER**, and that one page
   at 0.038 was optimistic rather than representative.

3. **The synthetic fixtures were flattering by an order of magnitude.**
   Tesseract scores 0.0000–0.0135 on the Arial renders and 0.1065–0.1854 on
   real scans of the same script. `tests/corpus/README.md` warned about
   exactly this; the numbers now quantify it. The plausible-CER ceiling in the
   accuracy tests is tiered accordingly (0.15 synthetic, 0.30 scan).

4. **Neither engine is anywhere near shippable on this material.** A WER of
   0.32 means roughly one word in three needs a human touch. This is the
   baseline that A2 (fine-tuning) and A3 (preprocessing) have to beat, and it
   is the first honest starting point the project has had.

### Preprocessing (ENHANCEMENT_PLAN A3), measured the same way

Tesseract `grc` over the same three fixtures, mean across pages:

| Chain | CER | WER |
|---|---|---|
| grayscale only (what shipped) | 0.1436 | 0.4479 |
| grayscale + deskew | 0.1491 | 0.4480 |
| **grayscale + despeckle** | **0.1224** | **0.3685** |
| grayscale + deskew + despeckle | 0.1222 | 0.3721 |

Despeckle is a **14.8% relative CER** and **17.7% relative WER** improvement
and wins every page. It is now the desktop composition root's default.

Deskew made things worse and is not wired in. These three pages are already
square, so the estimator buys an interpolation pass and a slightly wrong angle
for nothing. That is a fact about this corpus rather than about deskewing —
the stage recovers a known skew to within 0.2° in the unit tests — so the code
stays and the default does not. Revisit when a scan-tier fixture is crooked.

Adding deskew on top of despeckle changes CER by 0.0002 and makes WER worse,
which is noise at n=3. Two stages are not better than one here.

**The gate sees this as of 2026-09-05.** It did not at first: `engine_baselines.json`
and `tests/test_engine_accuracy.py` called the engine on raw fixture bytes, so
they measured the engine rather than the product. Despeckle's 14.8% was
invisible to them, and so would its removal have been. Both now run the
composition root's `_default_image_processor()`, imported rather than
reconstructed, so the two cannot drift apart.

The committed baselines moved accordingly, and these are the figures to cite:

| Fixture | CER (through the pipeline) | WER |
|---|---|---|
| `polytonic-scan-1` | 0.1191 | 0.3728 |
| `polytonic-scan-2` | 0.1653 | 0.4062 |
| `polytonic-scan-3` | 0.0828 | 0.3264 |
| **mean** | **0.1224** | **0.3685** |

The four synthetic fixtures did not move at all, which is itself a check:
despeckle has nothing to remove from a clean PIL render, so any change there
would have meant the stage was eating real glyphs.

### Variant ensembling does not pay on this corpus (2026-09-05)

ENHANCEMENT_PLAN A3 predicts 10–30% relative CER from recognizing each page
from N differently binarized images and merging the readings. Measured through
the real pipeline — Tesseract layout, per-line candidates, A4's merge — over
the three scan fixtures:

| Variants | Chosen CER | Merged CER | vs 1-variant | Merges fired |
|---|---|---|---|---|
| 1 | **0.1226** | 0.1226 | — | 0 |
| 2 | 0.1283 | 0.1283 | 4.6% worse | 0 |
| 3 | 0.1306 | 0.1290 | 5.2% worse | 64 |
| 4 | 0.1277 | 0.1230 | 0.3% worse | 56 |

**Every configuration is worse than the baseline.** A3's DoD requires that no
variant configuration be worse than plain grayscale; this fails it. The
feature stays in the tree, opt-in and defaulted off, but it must not be
described as an improvement.

Two mechanisms, both legible in the numbers:

1. **More candidates make the *chosen* line worse**, before any merge happens.
   `ScriptAwareReconciler` falls back to highest confidence, and Tesseract
   reports confident nonsense on binarized input — the same failure this
   repository already documents for Kraken on Latin URLs. Each extra variant
   is another chance for a confident wrong reading to win the line.
2. **Two variants cannot help, by construction.** With two candidates every
   disagreement is a 1–1 tie, ties go to the pivot, so the merge is a no-op:
   `merges=0` across 136 `SPLIT` lines. Only three or more candidates can
   outvote the pivot.

The merge does repair some of the damage the fan-out causes (3.7% relative at
four variants) but never recovers the baseline. It is cleaning up a mess that
would not exist without it.

#### Follow-up, 2026-09-09: the defect was in selection, not in variants

The table above measures a pipeline that let variants *compete* for the line.
That was the bug. A variant is the same engine on transformed input, so
letting one win selection means trusting self-reported confidence to say which
binarization the engine read better — the one signal this codebase keeps
catching in a lie. Selection now sees only the primary candidate; every
variant still reaches the merge, where agreement between independent readings
is real evidence.

| Variants | Chosen CER (before) | Chosen CER (after) | Merged CER (after) |
|---|---|---|---|
| 1 | 0.1226 | 0.1226 | 0.1226 |
| 3 | 0.1306 | **0.1237** | 0.1249 |
| 4 | 0.1277 | **0.1237** | **0.1217** |

The monotone degradation is gone: chosen CER is now identical at 3 and 4
variants (WER 0.3700 for both), so selection no longer tracks variant count.

It does not pin to exactly the 1-variant baseline, and the reason is specific
rather than noise. The filter ends in a fallback to all candidates, so on a
segment where the primary produced no blocks but a variant did, the variant is
still selectable — two such segments in this corpus. That fallback is correct,
since a variant reading beats no line at all, so the accurate claim is that
**variants affect selection only where the primary produced nothing.**

At four variants the merged output (0.1217) edges below the single-variant
baseline (0.1226) for the first time. That is 0.7% relative on three pages:
noise, not a result, and still nothing like the predicted 10–30%. What changed
is the sign — ensembling is no longer actively harmful.

What this does **not** show is that variant ensembling is worthless in
general. These three fixtures are clean 300 DPI scans of one well-printed
book, where Otsu and Sauvola have little to disagree about beyond Sauvola
being worse. The technique targets degraded material — shadowed gutters,
photographed pages, uneven illumination — and this corpus contains none of it.
Re-measure once A1 includes a genuinely degraded variety before drawing a
general conclusion in either direction.

Still open: five of the six target varieties (modern, ancient, Byzantine,
Pontian, critical-edition apparatus) have no scan-tier fixture at all, and all
three that exist come from one book by one publisher. `docs/ENHANCEMENT_PLAN.md`
A1 sizes the real corpus at 115 pages.

## Update, 2026-11-03: `polytonic-scan-1` ground truth was missing two lines

The transcription jumped from "…πραγματικότητα." straight to "Τοῦτο
φαίνεται…", dropping two printed lines ("Τὸ βυζαντινὸ κράτος … διά-/σωσή
του."). Every engine that read them was charged for text the reference did
not contain, so every scan-1 number above is pessimistic. Restored from a
full-resolution crop of the page, not from engine output.

Re-measured against the corrected reference. Tesseract is `grc` from
`tessdata_fast` through `_default_image_processor()` — the variant that
reproduces every other committed baseline exactly; `tessdata` and
`tessdata_best` do not. Kraken is the manifest default, 7.1.1 on CUDA, fed raw
fixture bytes as `test_kraken_beats_tesseract_on_the_scan_corpus` feeds it.

| Fixture | Kraken CER | Tesseract CER | Kraken WER | Tesseract WER |
|---|---|---|---|---|
| `polytonic-scan-1` | **0.0499** | 0.0761 | **0.2021** | 0.3200 |
| `polytonic-scan-2` | 0.1775 | **0.1653** | 0.4509 | **0.4062** |
| `polytonic-scan-3` | **0.0629** | 0.0828 | **0.2562** | 0.3264 |
| **mean** | **0.0968** | 0.1081 | **0.3031** | 0.3509 |

Tesseract moved only on scan-1 (0.1191 → 0.0761), as a reference fix should.
Kraken also moved on scan-2 and scan-3, whose references did not change
(0.1940 → 0.1775, 0.0780 → 0.0629), so part of its shift is the setup — Kraken
version, device, or input path — not the fix. That is not separated here.
The conclusion is unchanged: Kraken wins the corpus and loses scan-2.

## Update, 2026-11-04: Unlimited-OCR-2 as an opt-in voter

> Superseded wiring: since 2026-12-26 it no longer votes (see that update below). The
> accuracy figures here still stand.

[`baidu/Unlimited-OCR-2`](https://huggingface.co/baidu/Unlimited-OCR-2), a
dedicated document-OCR VLM, was run on the three scan fixtures through the
model's own `model.infer` (bf16, one 8 GB laptop GPU, ~140–175 s and 7.4 GB peak
VRAM per page). Its block markup was stripped to plain text and scored with
`omniocr.application.metrics` against the corrected references, beside the
Kraken and Tesseract numbers from the table above. Those come from different
input paths (Kraken on raw fixture bytes, Tesseract through
`_default_image_processor()`), so this is a comparison of setups on three
pages of one book, not a controlled engine bake-off.

| Fixture | Unlimited-OCR-2 CER | Kraken CER | Tesseract CER | Unlimited-OCR-2 WER |
|---|---|---|---|---|
| `polytonic-scan-1` | 0.0541 | **0.0499** | 0.0761 | 0.2084 |
| `polytonic-scan-2` | **0.0801** | 0.1775 | 0.1653 | 0.3013 |
| `polytonic-scan-3` | 0.0684 | **0.0629** | 0.0828 | 0.2893 |
| **mean** | **0.0675** | 0.0968 | 0.1081 | **0.2663** |

It has the best mean, mostly by not collapsing on scan-2, the page where both
box-grounded engines fail. It hallucinated no text. But its errors include
diacritic swaps that change meaning (`ἡ` read as `ἢ`), and it gives no
per-character confidence, so it is wired as one more voter, never as the
source (CLAUDE.md rule 1):

- **Opt-in.** `omniocr run … --unlimited-ocr-url http://host:30000/v1` adds it
  for the polytonic, ancient and Byzantine scripts on the `kraken` and
  `ensemble` engines. The CLI rejects the flag with `--engine tesseract` or any
  other `--script`, where it would never be called. The model is served
  separately behind an OpenAI-compatible endpoint (e.g. SGLang); the adapter
  imports no torch.
- **Zero confidence.** Its line blocks lose every confidence-weighted choice
  and mostly reach the output as aligned merge suggestions for the reviewer.
  On scan-1 it gave a candidate on 49 of 50 lines. One path does select its
  text: `ScriptAwareReconciler`'s homoglyph rule prefers the candidate that
  stayed in Greek script, so on a line where Kraken and Tesseract both emit
  Latin lookalikes (typically a majuscule heading) its reading becomes the
  line, unaudited diacritics included. (Closed on 2026-12-31: the rule now
  leaves out only readings by an engine with a Latin language pack, so Kraken's
  reading stays and outranks a zero-confidence one.)
- **Guarded by a circuit breaker, not retried.** A failure (usually a
  600 s timeout) skips the engine for one timeout's length instead of
  resubmitting the page.

**End to end, 2026-11-04.** The real `UnlimitedOCREngine.extract` was then
driven over HTTP (`scripts/check_unlimited_ocr.py`) against
`scripts/serve_unlimited_ocr.py`, a minimal OpenAI-compatible server wrapping
the same `model.infer` (SGLang itself is Linux-only). It ran twice:

- **With the model card's n-gram guard** (`no_repeat_ngram_size=35`,
  `ngram_window=128`), as the table above was measured: 0.0541 / 0.0801 /
  0.0684 CER, 95–136 s per page.
- **Without it**, as a default server decodes, since the adapter sends no
  sampling options beyond `temperature` 0: identical text and CER, at 1,915 /
  1,816 / 1,832 output tokens either way, 188–231 s per page on the same GPU.

So on these pages the guard changes nothing, and the adapter's request
(prompt `"Multi page parsing."`, `max_tokens` 8192) and parser reproduce the
model's own output. Nothing came near `max_tokens`; the truncation path
(`finish_reason` `length`, which this server derives from the token count) was
not exercised.

Limits: not yet run through SGLang, whose chat template and image
preprocessing may differ from `model.infer`; a page that makes the model
repeat itself could behave differently without the guard. The fixtures are
2008×2835 px, under the 3508 px cap, so no downscaling took place. Three
pages of one book, as above.

## Update, 2026-11-05: model choice on the ensemble path, and fine-tuning

Same three scan fixtures, full pipeline (`omniocr run`, Tesseract + Kraken ensemble), mean over
pages:

| Configuration | CER | WER |
|---|---|---|
| Tesseract alone | 0.1055 | 0.3446 |
| ensemble + `porson` | 0.1227 | 0.3743 |
| ensemble + `bsb10234118` (manifest default until 2026-12-30) | 0.0872 | 0.2755 |
| ensemble + `sophokle1v3soph` | 0.0775 | 0.2398 |

`sophokle1v3soph` beats the manifest default on all three pages. This disagrees with the ranking
above, which came from one Kraken-only page. The default is unchanged: three pages of one book
are too few to overturn it. `omniocr run --model-select bakeoff` picks per document.

**Fine-tuning works.** Leave-one-page-out: fine-tune `sophokle1v3soph` on two pages, score the
third. Training lines are the segmenter's own crops paired with the human transcription by fuzzy
match (43-48 lines per page, mean CER 0.03-0.06 between the paired lines). 12 epochs, learning
rate 1e-4, CPU, about 9.6 minutes per fold.

| Held-out page | CER base → tuned | WER base → tuned |
|---|---|---|
| scan 1 | 0.0411 → 0.0324 | 0.1726 → 0.1263 |
| scan 2 | 0.1430 → 0.1247 | 0.3527 → 0.2612 |
| scan 3 | 0.0485 → 0.0334 | 0.1942 → 0.1260 |
| mean | 0.0775 → 0.0635 | 0.2398 → 0.1712 |

About 18% fewer character errors and 29% fewer word errors. Limits: one book and typeface,
about 90 training lines, one hyperparameter setting, no held-out book. Expect less on a
different face.

## Update, 2026-12-26: a vision model for doubtful lines

Can a vision model repair the lines the ensemble reads badly? Measured on the three scan
fixtures (three pages of one book) with the default Kraken model and Tesseract `grc`.

**Finding the bad lines.** The character distance between the two engines' readings ranks bad
lines better than their confidence does (AUROC 0.94). At 0.15 it flags 30 of 141 lines and
catches 13 of the 15 worst. The engines average 0.116 CER on those 30.

**Reading them.** "Reviewer" is the CER if a person always keeps the better of the two texts.

| Model and input | CER | Better / worse than the ensemble | Reviewer |
|---|---|---|---|
| LightOnOCR-1B, line crop (best of five setups) | 0.760 | 4 / 10 | 0.104 |
| Unlimited-OCR-2, line crop (best setup) | 0.555 | 8 / 10 | 0.089 |
| **Unlimited-OCR-2, whole page** | **0.072** | **16 / 9** | **0.057** |

Crops fail because both models are built to read pages. On lines that were *not* flagged the
whole-page reading is worse than the ensemble (0.079 against 0.036, 56 lines), which is why only
flagged lines get a suggestion.

**Placing them.** The model may join a paragraph's lines, so a line is found by approximate
search in the page text. Searching for lines in the *wrong* page's reading gave a false match
only for lines of 6 and 10 characters, so lines under 12 are flagged and not matched.

**Through the real pipeline.** Kraken, Tesseract and the HTTP client ran for real, with a local
server replaying the recorded page readings: one call per page, 30 suggestions, 5 lines not
located, 1 rejected. On the 27 suggestions with a reference, CER is 0.113 for the ensemble and
0.080 for the suggestion (15 better, 9 worse). Nine in 27 are worse, so each needs a look at the
image.

**With the live model.** The same three pages through the merged pipeline, with Unlimited-OCR-2
answering: 30 suggestions, 5 not located, 1 rejected, CER 0.113 against 0.081 (15 better,
9 worse), 152–192 s per page. Six of the nine worse ones ended in a word printed across two lines,
which the model had joined. Cutting such words where the line cuts them brings the suggestions,
from the pipeline run again on the same live readings, to 0.067 (19 better, 5 worse).

Limits: 30 lines, one book, one typeface. Both cut-offs (0.15, 0.35) were chosen on these pages.
Reading a page took 92–112 s and peaked at 8.3 GB on an 8 GB laptop GPU. The cloud VLM was not
measured in this role.

## Update, 2026-12-26: 19 lines of the scan references did not match the print

Two independent readings of the three pages agreed with each other and not with the reference in
24 lines. Each was compared with an enlarged crop of the print. In 18 the reference was wrong: a
modernized or completed word (`πόλης` for the printed `πόλεως`, `δὲν` for `δὲ`), a wrong accent, or
a wrong letter. One more (`ῥύστης` for the printed `ρύστης`) was found on 2026-12-27 by reading the
whole page: the OCR had missed that line, so it was not in the comparison. These 19 lines are
corrected: 7 on scan-1, 5 on scan-2, 7 on scan-3. No person has checked them yet. Five more, where
the print is damaged or shows no accent, are unchanged and listed in appendix A of
[PROOFREAD_PLAN.md](PROOFREAD_PLAN.md). The last differed only in the character used for a numeral
sign.

Same engines, models and input paths as in the 2026-11-03 table. Scored against the old references,
this run gives that table's figures exactly, so the whole difference comes from the references:

| Fixture | Kraken CER | Tesseract CER | Kraken WER | Tesseract WER |
|---|---|---|---|---|
| `polytonic-scan-1` | **0.0469** | 0.0735 | **0.1916** | 0.3116 |
| `polytonic-scan-2` | 0.1758 | **0.1628** | 0.4464 | **0.4040** |
| `polytonic-scan-3` | **0.0607** | 0.0812 | **0.2500** | 0.3182 |
| **mean** | **0.0945** | 0.1058 | **0.2960** | 0.3446 |

Every figure above that was scored on these three pages uses the old references and is probably
slightly too high; only this table was measured again. Kraken still wins the corpus and loses scan-2.

## Update, 2026-12-27: two vision-model readings as proofreaders

Step 3 of [PROOFREAD_PLAN.md](PROOFREAD_PLAN.md), run on the three scan pages through OpenRouter with
`scripts/check_proofread.py`. Errors are characters, on lines without a planted error; typing style is not counted.

| Setup | Agreed changes | Not as the reference | Errors before → after | Planted errors restored | Disputed lines | Tokens in / out | Seconds a page |
|---|---|---|---|---|---|---|---|
| `anthropic/claude-opus-5.6` twice | 117 | 10 | 427 → 38 | 11 of 11 | 2 | 80,396 / 19,851 | 26 |
| `anthropic/claude-opus-5.6` + `google/gemini-4-neon` | 104 | 7 | 427 → 79 | 10 of 11 | 16 | 59,966 / 85,388 | 204 |

The second setup needs `--max-tokens 32000 --timeout 900`: at the default of 8,192 tokens all three Gemini answers were
cut off. At that day's prices a page cost about $0.24 with Opus twice and $0.50 to $0.60 with the two models.

The 10 differing changes were compared with enlarged crops of the print. Four are lines the reference does not
contain, and the changes match the print. One differs only in a space. Five are the open lines of the plan's
appendix A: in three the change shows what is printed (a raised dot, two missing accents). In the other two
(`δυτικὰ`, `τὰ`) the letter is damaged and could be ο or α; the grammar asks for α. So no change is clearly wrong,
and two are open.

The 7 differing changes of the two models are all among those 10, and only one of them (`τὰ`) is open. The two models
together therefore made at most 1 wrong change in 104, whichever way that letter is read.

Limits: three pages of one book. The crops were judged by Claude, not by a person, and the references had been
corrected after readings by Claude, so they are not independent of the first setup, and only partly of the second.

### Six pages of three other books

Measured on 2026-12-27 with `anthropic/claude-opus-5.6` + `google/gemini-4-neon`, on pages whose transcription two
people had checked on Greek Wikisource, independently of this project. Number after the title: page of the scan, then
the revision of the transcription.

| Book | Pages | Agreed changes | Not as the transcription | Errors before → after | Disputed lines |
|---|---|---|---|---|---|
| Καρκαβίτσας, *Λόγια της πλώρης* (1924) | 60 (113756), 150 (114762) | 40 | 4 | 176 → 80 | 10 |
| Φλέγελ, *Η Α. Θ. Παναγιότης ο Άνθιμος ο Ζ. εν Καλύμνω* | 20 (96514), 30 (96525) | 56 | 2 | 364 → 51 | 8 |
| *Apollonii Rhodii Argonautica* (1900) | 30 (155162), 70 (155596) | 42 | 0 | 105 → 32 | 20 |
| All | 6 | 138 | 6 | 645 → 163 | 38 |

Both readings restored 13 of 15 planted errors, and at least one restored all 15. In 35 of the 38 disputed lines one
of the readings was right; in 5 of the 38 the OCR was right already. The run cost $2.07, about $0.35 a page.

The 6 differing changes were compared with enlarged crops. In 5 the change shows what is printed and the transcription
does not: three accents (`νιᾶτα`, `τῆς`, `στεριές`) and two misprints of the book that the transcription corrected. One change
is wrong: the book prints `φυτέψη`, and both models offered `φυτέψῃ`, which is the correct spelling but not the printed
one. So 1 agreed change in 138 was wrong. **Two readings that agree can still correct the author**, which is why a
person has to look at the changes before accepting them.

Limits: only changes that differ from the transcription were compared with the print, so an error that the models and
the transcribers share would be missed. Spaces, quotation marks, apostrophes and dashes were not compared, because
Wikisource does not keep their printed form. A line counts as right when it occurs anywhere in the transcription of its
page, which has no printed line breaks. The crops were judged by Claude, not by a person. The pages and the scoring
script are not in the repository.

## Update, 2026-12-29: pages with a printed photo

`kraken.pageseg.segment` refuses a page with too many connected components and returns no lines. A photo printed in
dots does that, so Tesseract read those pages alone. `infrastructure/kraken_lines.py` now takes the photo out of a copy
of the page and asks Kraken again. Measured on a book of 74 scanned pages, 12 of them refused, with a Kraken model
trained on that book:

| The 12 pages, 2,829 words | CER | WER |
|---|---|---|
| Before: Tesseract alone | 0.128 | 0.351 |
| After | 0.057 | 0.073 |
| On line boxes from an earlier, longer set of rules | 0.051 | 0.063 |

The other 62 pages came out the same, letter for letter. The second try costs about 5 s, and a refused page needs it
once for the layout and once for recognition.

A grainy page without a photo is still left to Tesseract, because blanking grain would lose print. That was checked on
one fixture page and one drawn page with artificial grain.

Limits: one book. The sizes in the code were chosen on these same 12 pages, and the model was trained on them, so another
book will do worse. The reference was made by Claude and checked by no person. A few scraps of a photo can still be read
as text. The order of text beside a photo's caption is the subject of the next section.

## Update, 2026-12-29: reading order

On the same book, about a third of the wrong words were read correctly but came out in the wrong place. Kraken's line
order could put a caption, or one line of a column, in the middle of the text beside it. `kraken_lines.py` now orders the
lines itself: each column is read to its end, and a column that starts lower, such as a caption, comes later. No line's
own text changes for it. The whole book was read again with the book's own model:

| Pages | Words | WER before | WER after |
|---|---|---|---|
| All 68 scored pages | 27,035 | 0.0255 (689 wrong) | 0.0240 (650 wrong) |
| The 12 photo pages | 2,829 | 0.0728 | 0.0686 |
| The 10 pages held out of the model's training | 4,811 | 0.0366 | 0.0368 |

CER over all pages went from 0.0134 to 0.0120. The gain comes from a few pages: five account for 36 of the 39 words
(29, 31, 36, 52 and 59). The largest loss was one word, on page 35. An ordinary one-column page gains nothing, which is
why the held-out pages did not improve.

Limits:

- The two limits in the code were chosen on these same pages, so another book may gain less.
- Verse in two columns that Kraken joins into one line was still mixed (pages 35 and 36); see the next section.
- Pages with a usable text layer in the PDF keep the order of that layer (pages 5 to 9).
- Part of the order loss that is left is a matter of convention. The reference puts some captions after the paragraph
  they interrupt; the output keeps them where they are printed (page 17).

The slow tests in `tests/test_engine_accuracy.py` were run with this change and pass: 0.065 mean WER per page on the 12
photo pages (0.068 before; the table counts all words together) and 0.045 mean CER on the three scan fixtures with the
book's model. The default model still beats Tesseract on those fixtures.

## Update, 2026-12-29: verse in two columns

Kraken can run one line across two columns of verse, which mixed the stanzas on two pages of the same book.
`kraken_lines.py` now cuts such a line at the blank between the columns, but only when at least three other lines nearby
start where that blank ends. Justified print has blanks just as wide. A blank band across the page now also ends every
open column, because a running head had pulled the right column in front of the left. The whole book was read again:

| Pages | Words | Wrong before | Wrong after |
|---|---|---|---|
| All 68 scored pages | 27,035 | 650 (2.40%) | 580 (2.15%) |
| Page 35 | 455 | 56 | 27 |
| Page 36 | 460 | 46 | 5 |

CER over all pages went from 0.0120 to 0.0093. The other 66 pages have the same number of wrong words as before.

Limits:

- The rule was built on these two pages, and no other page has such verse. How it does on another book is not known.
- Page 35 was held out of the model's training but not of this rule, so the held-out figure (3.68% to 3.08%) improved
  because of the page the rule was made for.
- A list to be read row by row looks almost the same. On page 73 two other lines shared the start of the second column,
  against three or more in the verse. A longer list of that kind would be read column by column.

The three slow tests pass. The book's model now scores 0.024 mean CER on the three scan fixtures (0.045 before), one of
which is page 35.

## Update, 2026-12-30: one model for many books, now the default

`greek-polytonic_multibook.mlmodel` is `sophokle1v3soph` fine-tuned on 9,280 printed lines of 20 books, with
transcriptions from Wikisource (`models/README.md` lists the books). It replaces `bsb10234118` as the manifest default.
None of the measurements below uses a book it was trained on.

**Whole pages, through the pipeline** (Kraken and Tesseract `grc`):

| Pages | CER before → after | WER before → after |
|---|---|---|
| Λόγια της πλώρης (8) | 0.075 → 0.036 | 0.330 → 0.173 |
| Η Α. Θ. Παναγιότης ο Άνθιμος ο Ζ. εν Καλύμνω (7) | 0.119 → 0.022 | 0.499 → 0.136 |
| Apollonii Rhodii Argonautica (8) | 0.077 → 0.059 | 0.266 → 0.179 |
| Ο Κόδρος (8) | 0.112 → 0.009 | 0.443 → 0.048 |
| Κ. Π. Καβάφης (6) | 0.196 → 0.087 | 0.619 → 0.266 |
| **These 37 pages** | **0.111 → 0.045** | **0.421 → 0.171** |
| The three scan fixtures (mean) | 0.064 → 0.026 | 0.251 → 0.078 |

Of the 40 pages read, it was better on 39 and equal on one. Three title pages with fewer than 100 characters are left out
of the table because neither model reads them (CER above 0.47); it was better on those too.

**Kraken alone, on 945 lines of the same five books:**

| Model | CER | WER |
|---|---|---|
| **`greek-polytonic_multibook`** | **0.015** | **0.077** |
| `sophokle1v3soph` | 0.074 | 0.301 |
| `bsb10234118` | 0.097 | 0.374 |
| `porson` | 0.261 | 0.609 |

A model made for one book is still better on that book: on 490 held-out lines of the fixtures' book, this model scores
0.019 and the book's own model 0.011. `porson` is still better on the Argonautica (0.013 against 0.019).

Limits: the 945 lines are those an older Kraken model could match to the transcription, so they are easier than average.
The page scores include the running heads and notes that a transcription may leave out, which counts against both models. The books are
mostly 19th and early 20th century; Byzantine typefaces with ligatures were not measured. The scan fixtures scored 0.087
in November; their reference text and the pipeline have both been corrected since.

## Update, 2026-12-30: line finding on noisy scans

On a noisy scan the letters are broken into pieces. Kraken then takes the letters for smaller than they are and cuts one
line of print into overlapping strips, each read as a line of its own. `kraken_lines.py` now does two things:

- If more than 30% of the lines overlap, it looks again with letters 1.25, 1.5, 1.75 and 2 times as large, and stops at
  the first size where at most 10% do.
- It drops a low box that lies inside another line. Such a box is an accent or a speck, read a second time.

Measured on 533 pages of 25 books from Wikisource, with the default Kraken model alone:

| Pages | CER before → after | WER before → after | Better / worse |
|---|---|---|---|
| Cut into strips (52) | 0.394 → 0.043 | 0.659 → 0.154 | 51 / 1 |
| Only scraps (88) | 0.076 → 0.070 | 0.189 → 0.179 | 77 / 2 |

The first row leaves out pages with fewer than 300 characters and one book whose transcriptions do not match its pages; there
21 of 22 pages got better. Every other page gives the same lines as before, and so do the three scan fixtures and the 12 photo pages.

Through the pipeline with Tesseract, the mean CER of six such pages went from 0.547 to 0.036. On six pages of the Καβάφης
edition, which the model was not trained on, it went from 0.082 to 0.063.

Limits:

- 20 of the 25 books, and all the worst pages, were in the model's training. That flatters both columns. The gain is what counts.
- The two limits were chosen on these pages. 55 of the pages with strips were not used for the first choice, and 53 of them improved.
- One page got clearly worse (0.044 to 0.161): dirt along its edge stretches the boxes and joins two lines.
- A page with strips takes about 5 s longer each time its lines are found, which is twice a page. A scan of 3,840 x 5,850
  pixels takes up to a minute longer.
- Scans about 500 pixels wide are still refused by Kraken and left to Tesseract.

## Update, 2026-12-31: the default model trained further, and Latin words kept

**Voting.** The rule against Latin look-alikes left out every reading with more Latin letters than the others. With
Greek-only Tesseract that removed Kraken's correct `codd.` and kept Tesseract's `ςοὐά.`. It now leaves out only readings
by an engine that has a Latin language pack. Recalculated from stored readings of the 33 test pages with 300 characters
or more, words broken at a line end joined:

| Tesseract languages | CER before → after | WER before → after |
|---|---|---|
| `grc` | 0.0333 → 0.0264 | 0.1161 → 0.1070 |
| `grc+ell+eng` (default) | 0.0265 → 0.0263 | 0.1065 → 0.1065 |

Always choosing the better engine for each line would give 0.0248. The rest has to come from the model.

**Model.** `greek-polytonic_multibook.mlmodel` was fine-tuned for 8 more epochs on the same 20 books. The better line
finding matches 10,152 lines to their text instead of 9,280, and each line is also used as an artificially worn copy.
Both columns below use the current code, with Kraken and Tesseract `grc`:

| Pages | CER before → after | WER before → after |
|---|---|---|
| Λόγια της πλώρης (8) | 0.036 → 0.034 | 0.168 → 0.161 |
| Η Α. Θ. Παναγιότης ο Άνθιμος ο Ζ. εν Καλύμνω (7) | 0.022 → 0.022 | 0.136 → 0.132 |
| Apollonii Rhodii Argonautica (8) | 0.041 → 0.039 | 0.154 → 0.139 |
| Ο Κόδρος (8) | 0.010 → 0.008 | 0.051 → 0.047 |
| Κ. Π. Καβάφης (6) | 0.053 → 0.048 | 0.219 → 0.199 |
| **These 37 pages** | **0.032 → 0.030** | **0.142 → 0.132** |
| The three scan fixtures (mean) | 0.025 → 0.025 | 0.077 → 0.075 |

22 pages got better, 11 stayed the same and 4 got slightly worse (by 0.002 at most). With the default languages and
broken words joined, the 33 longer pages go from 0.0263 to 0.0240 CER and from 0.1065 to 0.0947 WER. Kraken alone, on
the 945 lines used above, goes from 0.0147 to 0.0126 CER and from 0.077 to 0.067 WER.

Tried and dropped: averaging the readings of several slightly altered copies of each line (0.0147 to 0.0141 for four
times the work).

Limits: no new typeface was added. ν read as υ, nearly all in the Argonautica, is still the largest confusion between
letters (73 cases, 98 before), and `porson` is still better on that book's lines (0.013 against 0.017).

## Update, 2026-12-31: more books and typefaces for the default model

`greek-polytonic_multibook.mlmodel` was fine-tuned for 6 more epochs. Its training data grew from 10,152 lines of 20 books
to 14,839 lines of 29 books, and 5,000 lines of the same books' text set in eight free Greek fonts, nearly half of them
in GFS Porson (`models/README.md` lists both). The five test books and the scan fixtures stayed out, and so did their
text. Both columns use the same code, with Kraken and Tesseract `grc`:

| Pages | CER before → after | WER before → after |
|---|---|---|
| Λόγια της πλώρης (8) | 0.0343 → 0.0328 | 0.1605 → 0.1549 |
| Η Α. Θ. Παναγιότης ο Άνθιμος ο Ζ. εν Καλύμνω (7) | 0.0215 → 0.0208 | 0.1322 → 0.1307 |
| Apollonii Rhodii Argonautica (8) | 0.0391 → 0.0324 | 0.1392 → 0.0870 |
| Ο Κόδρος (8) | 0.0084 → 0.0075 | 0.0470 → 0.0428 |
| Κ. Π. Καβάφης (6) | 0.0479 → 0.0490 | 0.1991 → 0.2011 |
| **These 37 pages** | **0.0295 → 0.0276** | **0.1323 → 0.1189** |
| The three scan fixtures (mean) | 0.0253 → 0.0245 | 0.0752 → 0.0723 |

23 pages got better, 9 stayed the same and 5 got worse. Most of the gain is in the Argonautica, the one test book in a
Porson typeface: ν read as υ fell from 73 cases to 1.

Kraken alone, on the 945 lines used above, goes from 0.0126 to 0.0095 CER and from 0.067 to 0.050 WER. On the
Argonautica's lines it now scores 0.009, better than `porson` (0.013), which had led on that book until now.

The three slow tests pass.

Limits:

- One page of Καβάφης got clearly worse (0.090 to 0.102); the other four that got worse lost 0.0014 at most. One scan
  fixture has one wrong character more (0.0202 to 0.0205).
- The other test books gained little.
- One of the three title pages with fewer than 100 characters, which are left out of the table, reads worse than before.
  Neither version reads any of the three.

## Reproducing

Kraken runs at roughly 60–90 s per page per model on CPU, so all three models
plus Tesseract take about 5 minutes for one page.

Tesseract baselines need the `grc` and `ell` packs from
[`tessdata_fast`](https://github.com/tesseract-ocr/tessdata_fast). The
standard `tessdata` and `tessdata_best` packs are different models and do not
reproduce `tests/corpus/engine_baselines.json`.

```bash
python -m omniocr.interfaces.cli run "PDFs for OCR/Πολυχρονιάδης Δεδούσης 2.0.pdf" --max-pages 1 --engine kraken --json
```

Unlimited-OCR-2 needs a CUDA GPU (7.4 GB peak) and a separate environment
with the model card's `torch`/`transformers` pins, which clash with Kraken's.
Serve the downloaded model from that environment, then score from this one:

```bash
python -I scripts/serve_unlimited_ocr.py /path/to/Unlimited-OCR-2 --port 30000
```

```bash
python scripts/check_unlimited_ocr.py http://127.0.0.1:30000/v1
```

Add `--ngram-guard` to the server for the model card's decoding settings.

Whether two vision-model readings can proofread a page (`docs/PROOFREAD_PLAN.md`, step 3) is measured
with the command below. It sends the three scan fixtures to the provider, two requests a page for each
pair of models, and needs `OMNIOCR_VLM_API_KEY`:

```bash
python scripts/check_proofread.py provider/model-a,provider/model-b provider/model-a,provider/model-a
```

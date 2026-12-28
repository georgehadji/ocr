# Which model does which job

Researched on 2026-12-28 from OpenRouter's documentation and its public model list (491 models, 357 of
them read images). Prices are dollars per million tokens, input / output, on that day.

**No published benchmark found covers polytonic Greek print.** The rankings for tables, forms and English
scans disagree with each other. So a price or a rank is a reason to test a model here, never to switch
to it. A default changes only after a measurement on this project's own pages.

## The jobs

| Job | Uses now | Verdict |
|---|---|---|
| Find the lines, read them | Kraken + Tesseract, on this computer | Stays: only these give the boxes and the text of record (CLAUDE.md rule 1) |
| Read a page with doubtful lines, locally | Unlimited-OCR-2 | Stays: measured, 0.072 CER on doubtful lines |
| Read such a page through OpenRouter | `anthropic/claude-sonnet-5.6` ($2 / $10) | Changed from `google/gemini-3.5-flash-lite`: fewest errors on average, at about 7 times the cost |
| Proofread every line, `--proofread` | No default. Measured: `anthropic/claude-opus-5.6` ($4 / $20) with `google/gemini-4-neon` ($3 / $15) | Stays the recommended pair: at most 2 wrong agreed changes in 242 |
| Rank dictionary suggestions | No model | No rerank model. See below |
| Read the PDF | PyMuPDF, on this computer | No PDF engine. See below |

## What was changed

The page reader's default model is now `anthropic/claude-sonnet-5.6`. About $0.03 a page instead of $0.004, only for
pages with doubtful lines and only with `OMNIOCR_ENABLE_VLM`. Its reading stays a suggestion.

Its `max_tokens` went from 2,048 to 8,192. A dense polytonic page is about 2,500 tokens before
its boxes, and [reasoning counts toward the same limit][reasoning], so a full page could be cut off. Only used
tokens are billed.

## Measured on 2026-12-28

**Page reader.** The three public scan fixtures, and two phone photos of another book (one modern page, one
ancient) that are not in the repository. Means are over the pages that gave an answer:

| Model | Price | Pages read | Scans, CER / WER | Modern photo | Ancient photo | Cost a page |
|---|---|---|---|---|---|---|
| `anthropic/claude-sonnet-5.6` | $2 / $10 | 5 of 5 | **0.023 / 0.029** | **0.000 / 0.000** | 0.020 / 0.125 | $0.028 |
| `google/gemini-4-hydrogen` | $1.50 / $7.50 | 5 of 5 | 0.032 / 0.063 | 0.005 / 0.029 | **0.019 / 0.118** | $0.033 |
| `openai/gpt-6-luna` | $0.10 / $0.50 | 5 of 5 | 0.061 / 0.148 | 0.004 / 0.018 | 0.068 / 0.287 | $0.003 |
| `google/gemini-3.5-flash-lite` (the old default) | $0.30 / $2.50 | 3 of 5 | 0.065 / 0.119 (2 pages) | connection lost | 0.917 / 0.978 | $0.004 |
| `anthropic/claude-haiku-5.5` | $0.10 / $0.50 | 3 of 5 | 0.319 / 0.779 (1 page) | 0.015 / 0.041 | 0.081 / 0.265 | $0.001 |

The old default returned an empty answer on one scan and stopped after 7 blocks on the ancient photo. The lost
connection is not the model's fault. Haiku twice answered without the line boxes the program needs.

```bash
python scripts/check_unlimited_ocr.py https://openrouter.ai/api/v1 --models \
  google/gemini-3.5-flash-lite anthropic/claude-haiku-5.5 openai/gpt-6-luna \
  google/gemini-4-hydrogen anthropic/claude-sonnet-5.6
```

**Proofreading at `low` effort.** The three scan fixtures; the first row is the earlier run at the default effort:

| Pair and effort | Agreed changes | Not as the reference | Errors before → after | Planted errors restored | Disputed lines | Tokens in / out | Seconds a page |
|---|---|---|---|---|---|---|---|
| Opus 5.6 + `gemini-4-neon`, `medium` | 104 | 7 | 427 → 79 | 10 of 11 | 16 | 59,966 / 85,388 | 204 |
| Opus 5.6 + `gemini-4-neon`, `low` | 115 | 10 | 427 → 44 | 11 of 11 | 8 | 59,966 / 31,784 | 95 |
| Opus 5.6 + `gemini-4-hydrogen`, `low`, and the modern photo | 129 | 8 | 472 → 52 | 14 of 15 | 12 | 78,439 / 40,613 | 120 |

At `low`, no differing change is clearly wrong and two are open: the two damaged letters of appendix A in
[PROOFREAD_PLAN.md](PROOFREAD_PLAN.md) (`δυτικὰ`, `τὰ`). The others match the print, or correct one error of a line
and leave another. So both pairs made at most 2 wrong changes, in 115 and in 129. That meets the plan's limit (1 in
about 120, and less than half of the errors left) only if at least one of the two letters is an α.
`low` wrote 63% fewer tokens than `medium` with the same pair. The effort is not sent by `--proofread` today, and it
is part of the key of a stored answer: a new default would make every stored book be paid for again.

```bash
python scripts/check_proofread.py --reasoning low --max-tokens 32000 --timeout 900 \
  anthropic/claude-opus-5.6,google/gemini-4-neon anthropic/claude-opus-5.6,google/gemini-4-hydrogen
```

Limits: five pages of two books, one run each. The transcriptions of the photos were made by Claude and checked by no
person, and the references of the scans were corrected after readings by Claude. Both can favour the Claude models.
The ancient photo was not scored in proofreading, nor the modern one with `gemini-4-neon`: connections were lost.

## Not used, and why

- **[Rerank][rerank].** These models score how well a text answers a query, and see no image. Studies of
  historical documents report that correcting OCR text without the image often makes it worse
  ([arXiv 2510.06743](https://arxiv.org/html/2510.06743v1),
  [arXiv 2504.00414](https://arxiv.org/html/2504.00414v1)).
- **[PDF engines][pdfs]** (`mistral-ocr`, $2 per 1,000 pages; `cloudflare-ai`, free; `native`). They would send the
  whole book, and OpenRouter's guide shows no line boxes to check the text against. Unmeasured on polytonic print.
- **[Batch requests](https://openrouter.ai/docs/batch-quickstart).** Half the price for both proofreading models,
  with answers within 24 hours. It needs a submit-and-collect step that `--proofread` does not have, and does
  not support Zero Data Retention.

Sources: [model list][models], [images][images], [reasoning][reasoning], [rerank][rerank], [PDFs][pdfs].

[models]: https://openrouter.ai/docs/api/api-reference/models/list-all-models-and-their-properties
[images]: https://openrouter.ai/docs/guides/overview/multimodal/image-understanding
[reasoning]: https://openrouter.ai/docs/guides/best-practices/reasoning-tokens
[rerank]: https://openrouter.ai/docs/guides/overview/multimodal/rerank
[pdfs]: https://openrouter.ai/docs/guides/overview/multimodal/pdfs

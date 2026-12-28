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
| Read such a page through OpenRouter | `google/gemini-3.5-flash-lite` ($0.30 / $2.50) | **Never measured.** Candidates below |
| Proofread every line, `--proofread` | No default. Measured: `anthropic/claude-opus-5.6` ($4 / $20) with `google/gemini-4-neon` ($3 / $15) | Stays the recommended pair: at most 2 wrong agreed changes in 242 |
| Rank dictionary suggestions | No model | No rerank model. See below |
| Read the PDF | PyMuPDF, on this computer | No PDF engine. See below |

## What was changed

The page reader's `max_tokens` went from 2,048 to 8,192. A dense polytonic page is about 2,500 tokens before
its boxes, and [reasoning counts toward the same limit][reasoning], so a full page could be cut off. Only used
tokens are billed.

## To measure next

**Page reader.** Three public fixture pages per model, against the present default:

| Model | Price | Why |
|---|---|---|
| `google/gemini-3.5-flash-lite` | $0.30 / $2.50 | the present default |
| `anthropic/claude-haiku-5.5` | $0.10 / $0.50 | cheaper and newer |
| `openai/gpt-6-luna` | $0.10 / $0.50 | cheaper and newer |
| `google/gemini-4-hydrogen` | $1.50 / $7.50 | newer family of the present default |
| `anthropic/claude-sonnet-5.6` | $2 / $10 | half the price of Opus |

```bash
python scripts/check_unlimited_ocr.py https://openrouter.ai/api/v1 --models \
  google/gemini-3.5-flash-lite anthropic/claude-haiku-5.5 openai/gpt-6-luna \
  google/gemini-4-hydrogen anthropic/claude-sonnet-5.6
```

**Proofreading.** Most of the money goes to Gemini's reasoning. In the measurement of 2026-12-27 it wrote about
25,000 tokens a page and Opus about 3,300, so Gemini cost about $0.40 of the $0.52 a page. No effort is sent
today, which means `medium` for both. `low` is the lowest that either accepts:

```bash
python scripts/check_proofread.py --reasoning low --max-tokens 32000 --timeout 900 \
  anthropic/claude-opus-5.6,google/gemini-4-neon anthropic/claude-opus-5.6,google/gemini-4-hydrogen
```

The limit to pass is the one in [PROOFREAD_PLAN.md](PROOFREAD_PLAN.md): at most 1 wrong change in about 120 agreed
ones, and less than half of the OCR's errors left. The effort is part of the key of a stored answer: a new
default would make every stored book be paid for again.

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

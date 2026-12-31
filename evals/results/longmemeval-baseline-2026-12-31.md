# LongMemEval_S baseline — 2026-12-31

The "before" number for the living-memory redesign
(`docs/design/2026-12-31-living-memory-design.md` §H). Data:
[longmemeval-baseline-2026-12-31.json](longmemeval-baseline-2026-12-31.json).

## Conditions

| | |
|---|---|
| product code | `2e6e339` (v0.1.99 + the living-memory design doc); harness `evals/longmemeval.py` run uncommitted on top of it |
| dataset | `longmemeval_s_cleaned.json` (2025-09 cleaned release, HuggingFace `xiaowu0162/longmemeval-cleaned`), sha256 `d6f21ea9…3a442` |
| embedder | Ollama `bge-m3`, through `MemoryRecall.backfill`; vectors cached by content across runs |
| recall | Lane 1 `MemoryRecall.search`, clock pinned to each question's date, 30-day half-life, no curated facts |
| chat model | `gemini/gemini-3.8-flash` via `Task.CHAT_TEXT`, thinking level `low` |
| judge | **the same model**, official LongMemEval prompts, temperature 0, `'yes' in reply` — not GPT-4o |
| seed | 20261231 |
| session pass | none — this build has no in-session writes, so the answer context is recall only |

## Retrieval — all 470 answerable questions, zero model calls

k counts **messages** the daemon would inject, not sessions; `_abs` questions excluded.

| type | n | any@5 | any@10 | all@5 | all@10 | turn@5 | turn@10 |
|---|---|---|---|---|---|---|---|
| single-session-user | 64 | 1.000 | 1.000 | 1.000 | 1.000 | 0.922 | 0.938 |
| single-session-assistant | 56 | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 | 0.982 |
| single-session-preference | 30 | 0.833 | 0.900 | 0.833 | 0.900 | 0.633 | 0.700 |
| knowledge-update | 72 | 1.000 | 1.000 | 0.389 | 0.514 | 0.917 | 1.000 |
| multi-session | 121 | 0.967 | 0.984 | 0.587 | 0.785 | 0.851 | 0.917 |
| temporal-reasoning | 127 | 0.937 | 0.976 | 0.646 | 0.772 | 0.811 | 0.898 |
| **all** | **470** | **0.964** | **0.983** | **0.694** | **0.802** | **0.849** | **0.921** |

`any` = some answer session is among the recalled messages' sessions; `all` = every
one is; `turn` = some recalled message is itself an evidence turn.

## Answer — stratified 50 (round-robin over type)

| type | correct |
|---|---|
| single-session-user | 8/8 |
| single-session-assistant | 7/8 |
| single-session-preference | 2/8 |
| knowledge-update | 8/9 |
| multi-session | 4/9 |
| temporal-reasoning | 4/8 |
| **all** | **33/50 = 66%** |

One abstention question landed in the sample (correct). Cost gate: the first 10 cost
$0.037, 50 projected $0.18 against a $30 cap. Whole run: 271,790 input + 5,990 output
tokens, **$0.15 at assumed prices** ($0.50 / $3.00 per million; the repo keeps no
price table, so check against the real price of the routed model).

## How far to trust it

- **The judge is the model being judged.** Comparable only to another run of this harness.
- **50 questions, 8–9 per type**: one question is 11–12 points within a type. Read per-type
  answer numbers as direction, not level.
- **Retrieval is near ceiling on `any`**: the haystack is mostly ShareGPT/UltraChat filler
  unlike the user's own sessions, so finding *a* right session is easy. The redesign's
  signal is in `all@k` (multi-session, knowledge-update) and in answer accuracy.
- `evidence_in_context` in the JSON is 50/50 because it only asks whether *any* answer
  session reached the prompt (recall or the 20-row window); it does not mean the prompt
  had everything. Multi-session and temporal failures are mostly counting/ordering across
  sessions with six recalled messages; preference failures are generic advice that never
  used the recalled preference.
- English data against recall tuned for Korean; the time and recall blocks are Korean.
- **Embedder outages**: the resident daemon restarted during the run and took its Ollama
  with it, twice; those 2 questions were re-ingested once Ollama answered again and scored
  on a full index. The JSON's `retries_after_embedder_outage: 4` also counts the two
  futile retries of the question below.
- **One question (4388e9dd) scored with 416/477 vectors.** One turn exceeds bge-m3's
  context; Ollama answers HTTP 400, `MemoryRecall.backfill` stops at the failing batch, and
  because it walks newest-first the 61 older rows are never embedded. That is a product
  defect, not a harness one: on a real install one over-long message would stop every
  later startup backfill at the same place.

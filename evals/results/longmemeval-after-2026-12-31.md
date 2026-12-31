# LongMemEval_S after the living-memory redesign — 2026-12-31

The "after" number beside [the baseline](longmemeval-baseline-2026-12-31.md)
(`docs/design/2026-12-31-living-memory-design.md` §H). Data:
[longmemeval-after-2026-12-31.json](longmemeval-after-2026-12-31.json).

**In one line:** retrieval is unchanged question for question; answers went 33/50 →
35/50 with the session pass, which is inside the noise of this sample.

## Conditions

| | baseline | after |
|---|---|---|
| product code | `2e6e339` (v0.1.99 + design doc) | `d5c912b` (every living-memory task merged) |
| harness | uncommitted on top of it | `1d986e6` for both answer runs; the retrieval run from the same harness uncommitted on `d5c912b` |
| dataset | `longmemeval_s_cleaned.json`, sha256 `d6f21ea9…3a442` | the same file |
| embedder | Ollama `bge-m3`, vectors cached by content | the same, the same cache (35 misses in 232,535 lookups) |
| recall | Lane 1 `MemoryRecall.search`, clock pinned to the question's date, 30-day half-life | the same |
| chat / judge model | `gemini/gemini-3.8-flash`, thinking `low`; judge is **the same model**, official prompts, temperature 0 | the same |
| seed, sample | 20261231; all 470 answerable for retrieval, stratified 50 for answers | the same 470 and the same 50 |
| session pass | none existed | `Reflection.run_session` over every haystack session (`--with-session-pass`), `Task.REFLECTION` = `gemini/gemini-3.8-flash` |

What `--with-session-pass` does: each haystack session is one conversation (a
`session_id` on every row). After the haystack is written and indexed, the product's
session pass goes over each session, oldest first, with the clock at that session's
last row + the 20-minute quiet gap. The answer prompt is then `Companion.context` on
the question's date, with the `StandingReader` `daemon/app.py` wires: recall's six
messages, the curated facts the search appends (at most 50), the standing instructions.

## Retrieval — all 470 answerable questions, zero model calls

k counts **messages**; `_abs` questions excluded. Every cell is the same as the baseline.

| type | n | any@5 | any@10 | all@5 | all@10 | turn@5 | turn@10 |
|---|---|---|---|---|---|---|---|
| single-session-user | 64 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 0.922 → 0.922 | 0.938 → 0.938 |
| single-session-assistant | 56 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 0.875 → 0.875 | 0.982 → 0.982 |
| single-session-preference | 30 | 0.833 → 0.833 | 0.900 → 0.900 | 0.833 → 0.833 | 0.900 → 0.900 | 0.633 → 0.633 | 0.700 → 0.700 |
| knowledge-update | 72 | 1.000 → 1.000 | 1.000 → 1.000 | 0.389 → 0.389 | 0.514 → 0.514 | 0.917 → 0.917 | 1.000 → 1.000 |
| multi-session | 121 | 0.967 → 0.967 | 0.984 → 0.984 | 0.587 → 0.587 | 0.785 → 0.785 | 0.851 → 0.851 | 0.917 → 0.917 |
| temporal-reasoning | 127 | 0.937 → 0.937 | 0.976 → 0.976 | 0.646 → 0.646 | 0.772 → 0.772 | 0.811 → 0.811 | 0.898 → 0.898 |
| **all** | **470** | **0.964 → 0.964** | **0.983 → 0.983** | **0.694 → 0.694** | **0.802 → 0.802** | **0.849 → 0.849** | **0.921 → 0.921** |

Compared row by row, not only in the totals: all six flags are identical for all 470
questions. That is what this mode can show and no more. The redesign's retrieval
signals - a fact pointing back at the row it rests on, an entity named in the
question, a time word - all read what a session pass wrote, and with zero model calls
nothing was written; the time words it parses are Korean and the questions are
English. So this is a **no-regression check** on plain recall, not a measurement of the
new signals. Retrieval over a haystack the pass had settled was not run (it would cost
about $0.17 a question, see below).

One row did change underneath: `4388e9dd` indexed 477/477 vectors, where the baseline
had 416/477 because one over-long turn stopped the backfill. Its flags were already all
true. Vector lane not ok: 0. Incomplete index: 0. Embedder outages: 0.

## Answer — the same stratified 50

| type | baseline `2e6e339` | `d5c912b`, no session pass | `d5c912b`, session pass |
|---|---|---|---|
| single-session-user | 8/8 | 8/8 | 8/8 |
| single-session-assistant | 7/8 | 7/8 | 7/8 |
| single-session-preference | 2/8 | 2/8 | 3/8 |
| knowledge-update | 8/9 | 8/9 | 8/9 |
| multi-session | 4/9 | 4/9 | 5/9 |
| temporal-reasoning | 4/8 | 3/8 | 4/8 |
| **all** | **33/50 = 66%** | **32/50 = 64%** | **35/50 = 70%** |

No errors in either run; the one abstention question is correct in all three.

Question by question against the baseline, the session-pass run gained 4 and lost 2
(gained: preference `0a34ad58`, `07b6f563`, multi-session `55241a1f`, temporal
`gpt4_93159ced`; lost: preference `fca70973`, temporal `gpt4_c27434e8`). Against the
no-pass run at the same commit: gained 4, lost 1. Neither is distinguishable from no
change (exact sign test, p = 0.69 and p = 0.38).

The middle column is the noise floor measured: the same prompt path with nothing new
in it moved one question (`gpt4_c27434e8`, true → false) between two runs. A second
sign of it: `59524333` was judged wrong in a one-question smoke run of the session
pass and right in the 50.

The session passes themselves: 2,414 sessions, **all `written`**, none retried, none
unavailable. 2,731 facts stored (2,666 in force at the end, 53 a question), 12 standing
instructions, 2,548 entity notes, 156 observations, 955 lines in the passes'
`problems` (what cleaning and the verifier refused). 40 of 50 questions had 50 facts in
the prompt - the tier's ceiling - and 34 had more in force than the ceiling admits.

## Cost

Prices as the baseline assumed: $0.50 / $3.00 per million tokens (the repo keeps no
price table).

| run | tokens in + out | at reported tokens | with thinking tokens |
|---|---|---|---|
| retrieval 470 | none | $0 | $0 |
| answer 50, session pass | 12,980,641 + 748,663 | $8.74 | **$8.88** |
| - of which the passes | 12,597,336 + 742,488 | $8.53 | |
| - of which answer + judge | 383,305 + 6,175 | $0.21 | |
| answer 50, no session pass | 274,777 + 5,263 | $0.15 | $0.16 |
| smoke (1 question, session pass) | 247,133 + 13,620 | $0.16 | not metered |

Cost gate: the first 10 cost $1.73, 50 projected $8.64 against the $30 cap. About $9.2
in all. Wall time: retrieval under 3 minutes, the session-pass 50 20 minutes at 10 questions
at once.

"With thinking tokens" is a correction this run found: `daemon/llm/providers/gemini.py`
reports `candidatesTokenCount` as `output_tokens` on the stated ground that it already
contains the thinking tokens. On `gemini-3.8-flash` it does not (`totalTokenCount` =
prompt + candidates + thoughts, read off two raw responses). The harness now counts
them for the gate; the baseline's $0.15 was priced without them, as is every token
figure the product logs.

## How far to trust it

- **The judge is the model being judged.** Comparable only to another run of this harness.
- **50 questions, 8–9 per type**: one question is 11–12 points within a type and 2 points
  overall. Every per-type movement here is exactly one question.
- **+2 overall is not a result.** The same code without the pass moved by one on its
  own. A real difference of this size would need a few hundred questions to see; at
  ~$0.18 a question that is the whole 500 for about $90.
- **`any@k` is at its ceiling** and so was never going to move; the redesign's place
  to show up in retrieval is `all@k`, and this mode cannot exercise it (above).
- `evidence_in_context` is 50/50 in all three runs for the reason the baseline gave: it
  asks whether *any* answer session reached the prompt.
- **Not measured: whether the answering fact was extracted, and whether it was among the
  50 injected.** The per-question data dirs are deleted after each question, so no fact
  text was read. With 53 facts a question in force and a ceiling of 50, some questions'
  facts were cut by importance; that is the product's rule, and its effect here is unknown.
- **What the harness's session pass is not**: sessions that start within 20 minutes of
  each other (3,492 pairs in the file) would be one conversation to the real tracker and
  are kept apart here; the nightly pass and its tidy never run; the pass shares the
  store connection the haystack was written through instead of opening its own.
- English data against prompts written in Korean (the pass's, the time block, the recall
  block), as in the baseline.
- Sessions were settled in date order; 211 of the 500 haystacks are not in date order in
  the file, and rows are still written in file order as the baseline wrote them.

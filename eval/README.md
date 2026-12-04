# Evaluation harness

Measures whether a change to retrieval actually helps, instead of guessing.

RAG fails in two separate ways and they need separate measurement:

1. **Retrieval failed** — the right chunk never reached the model. No prompt
   can fix this.
2. **Generation failed** — the right chunk was there and the model still got
   it wrong.

Retrieval metrics here are free and instant (question embeddings are cached,
everything after that is numpy). Answer-level checks cost Groq calls and are
opt-in.

The harness imports the production functions from `youtube_chatbot.py`
(`combine_scores`, `select_indices`) rather than reimplementing scoring, so
what is measured is exactly what the app does.

## Use

```bash
# 1. Load a few videos in the app first, so video_data/ is populated.
#    At least one long video - retrieval over 2 chunks measures nothing.

python eval/generate_dataset.py --per-video 25   # writes eval/dataset.json
python eval/run_eval.py                          # metrics (free)
python eval/run_eval.py --answers                # + timestamp check (uses Groq)
python eval/sweep.py                             # try 384 parameter combos
```

Every `run_eval.py` run is appended to `results.json` and rendered into
[RESULTS.md](RESULTS.md), with a column saying what changed since the run
before. Add a note with `--label`:

```bash
python eval/run_eval.py --label "floor 0.75"

# re-measure an old configuration without editing the code
python eval/run_eval.py --label "baseline" --set min_semantic=0.25 --set k=6

python eval/run_eval.py --no-save                # scratch run, not recorded
```

The point is comparison over time. A single number today says little; "this
change took context from 7.2 chunks to 4.4 with no loss of accuracy" is the
useful statement, and it needs yesterday's number to exist.

## Where the test questions come from

`generate_dataset.py` takes chunks spread across each video and asks Groq to
write a question that chunk — and only that chunk — answers. The source chunk
is therefore the known correct answer, with no manual labelling.

The prompt explicitly demands paraphrase. A generated question that reuses the
passage's own wording makes embedding search look better than it is; an early
version of this harness scored 100% on everything and proved nothing.

**Negatives** are built two ways: a real question aimed at a *different* video
(harsh, because it is a plausible question), and nonsense questions. A good
retriever should send very little context for both.

## Metrics

| Metric | Meaning |
|---|---|
| `hit rate` | the gold chunk was among those actually sent to the model |
| `recall@1/3/5` | where the gold chunk ranked |
| `MRR` | mean reciprocal rank — moves before hit rate does |
| `mean chunks sent` | context cost, and noise the model must ignore |
| `mean chunks (negatives)` | **lower is better** — should approach 1 |
| `timestamps valid` | every `[MM:SS]` cited appears in the retrieved chunks |

The timestamp check needs no judge model: the prompt forbids inventing times,
so a regex over the answer compared against the retrieved context catches
violations exactly.

## Groundedness: does the answer follow from the context?

Everything above stops at *"the right passage reached the model"*. It says
nothing about what the model then did with it. A system can score 100% on
retrieval and still answer from memory, contradict the passage, or confidently
answer a question the video never addresses.

```bash
python eval/run_eval.py --grounded
```

Two measures, pulling in opposite directions:

| Metric | On | Meaning |
|---|---|---|
| `grounded_rate` | answerable questions | every claim in the answer appears in the retrieved text |
| `refusal_rate` | unanswerable questions | the model declined instead of inventing |

Both are needed. A model that refuses everything scores perfectly on the
second and uselessly on the first.

### Check the judge before believing the judge

This is an LLM grading an LLM, which is weak evidence unless the grader is
itself tested. Run it alone against four cases with one right answer each:

```bash
python eval/groundedness.py
```

It exits non-zero if the judge gets any of them wrong, and says so plainly:
*"Treat any groundedness figure from this run as unreliable."*

That gate is not decoration. While building this the judge scored **1/4**, and
two of the three failures were in the grading code rather than the model:

- `max_tokens=10` for a one-word verdict returned an empty string every time,
  because the model spends tokens reasoning before it emits content.
- `SUPPORTED` is a substring of `UNSUPPORTED`, and matching without word
  boundaries turned every negative verdict into its opposite. That one is the
  dangerous kind: the resulting numbers look entirely plausible, and flatter
  the system.

### Who grades

Gemini grades first and Groq is the fallback. Groq writes the answers, so a
model marking its own homework is weak evidence — and Groq is the scarce
resource, at 8,000 tokens a minute. Grading through it starved answering: the
first real run graded 3 of 8 answers and 2 of 6 negatives, which is not a
sample worth reporting. The run prints which judge was used, because the two
are not interchangeable evidence.

## A caveat worth keeping

`sweep.py` ranks by one number that trades hit rate against context size. That
score cannot see everything. It ranked `neighbour_radius = 0` first, which
would have cut "the chunk continuing the answer is also sent" from 82% to 46%
— a real regression in answer quality that no retrieval metric detects.

Check a sweep winner against what it is optimising before adopting it.

## Alternatives considered

[RAGAS](https://docs.ragas.io) is the standard library for this (faithfulness,
answer relevancy, context precision/recall). It was not used because every
metric costs LLM calls, which is expensive against free-tier quotas, and
because wiring Groq + Gemini into its OpenAI-shaped defaults is more work than
the ~300 lines here.

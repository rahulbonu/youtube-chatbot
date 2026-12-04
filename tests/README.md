# Tests

```bash
pip install pytest
pytest tests/ -q
```

89 tests, well under a second, **no API keys required**.

## What these cover, and what they don't

These are unit tests over **pure functions** — the parts that take input and
return output with no network, no model and no randomness:

| File | Covers |
|---|---|
| `test_urls_and_time.py` | YouTube link shapes, timestamp formatting, ISO durations |
| `test_retrieval.py` | Score blending, the relevance floors, neighbour expansion, the context cap |
| `test_routing_and_segments.py` | Whole-video question detection, overview coverage, follow-up queries, long-video segmenting |

They do **not** measure answer quality. Nothing here tells you whether
retrieval finds the right passage on a real video — that is a different
question, measured separately in [`eval/`](../eval/) against real transcripts,
and reported in [`eval/RESULTS.md`](../eval/RESULTS.md).

The split matters: these tests pin down **rules**, the eval measures
**results**. A sweep can tune the parameters into a configuration that scores
well overall while quietly breaking a rule — sending duplicate chunks, running
off the end of the video, exceeding the token budget. These tests catch that;
the eval wouldn't.

## Why no mocked API calls

Mocking Groq and Gemini would mostly test the mocks. The functions worth
pinning down are deterministic, and the parts that aren't are better measured
against real videos than asserted against fake responses.

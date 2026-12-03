"""Add harder cases to an existing eval/dataset.json.

The questions in `positives` are each answerable from a single chunk, because
that is how they are generated. Real use is not like that, and a 100% hit rate
on easy cases hides whatever is failing on hard ones. This adds three kinds:

  multi_chunk  one question needing two passages from far apart in the video
  followups    a two-turn exchange whose second turn is context-dependent
  global       whole-video questions no retrieval can serve ("main themes?")

    python eval/generate_hard_cases.py
    python eval/generate_hard_cases.py --multi 12 --followups 12
"""

import argparse
import json
import random

import common
import youtube_chatbot as yc
from generate_dataset import first_marker, parse_json_array, strip_marker
from langchain_core.prompts import ChatPromptTemplate

MIN_CHUNKS = 5
MAX_TOKENS = 600

MULTI_PROMPT = ChatPromptTemplate.from_template("""
Two passages from different parts of one video transcript:

PASSAGE A:
{a}

PASSAGE B:
{b}

Write ONE question that genuinely needs BOTH passages to answer - a
comparison, a connection, or something combining them. Someone reading only
one passage must not be able to answer it fully.

Rules:
- Paraphrase; do not copy distinctive wording from either passage.
- Plain language, under 25 words.
- No timestamps, no mention of "passages".

Return ONLY JSON: {{"question": "..."}}
""")

FOLLOWUP_PROMPT = ChatPromptTemplate.from_template("""
A passage from a video transcript:

{passage}

Write a realistic TWO-TURN exchange between a student and a tutor about it.

- "first": a clear standalone question this passage answers.
- "followup": what the student asks NEXT. It must be short and depend on
  the previous turn to make sense - using words like "that", "it", "this",
  "the second one" - and still be about the SAME passage.

The follow-up must be meaningless on its own, the way real follow-ups are.

Return ONLY JSON: {{"first": "...", "followup": "..."}}
""")

GLOBAL_QUESTIONS = [
    "What are the main themes of this video?",
    "Summarise the most important advice given here.",
    "What does the speaker want the viewer to do differently?",
    "How is this video structured from start to finish?",
]


def ask_json(chain, payload, keys):
    message = yc.invoke_summary_with_retry(
        chain, payload,
        budget_tokens=yc._estimate_tokens(payload, MAX_TOKENS),
    )
    raw = (getattr(message, "content", "") or "").strip()

    # the single-object prompts return {...}, parse_json_array wants [...]
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        return None

    try:
        return json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        items = parse_json_array(raw)
        return items[0] if items else None


def build_multi(video_id, video, count, keys, rng):
    chunks = video["chunks"]
    if len(chunks) < 6:
        return []

    chain = MULTI_PROMPT | yc.get_llm(keys.groq, MAX_TOKENS)
    rows = []
    gap = max(2, len(chunks) // 4)

    for _ in range(count):
        a = rng.randrange(0, len(chunks) - gap)
        b = a + gap

        item = ask_json(chain, {
            "a": strip_marker(chunks[a])[:700],
            "b": strip_marker(chunks[b])[:700],
        }, keys)

        if not item or len(str(item.get("question", ""))) < 10:
            continue

        rows.append({
            "question": item["question"].strip(),
            "video_id": video_id,
            "gold_chunks": [a, b],
        })
        print(f"    multi {video_id}: {len(rows)}/{count}")

    return rows


def build_followups(video_id, video, count, keys, rng):
    chunks = video["chunks"]
    chain = FOLLOWUP_PROMPT | yc.get_llm(keys.groq, MAX_TOKENS)
    rows = []
    picked = rng.sample(range(len(chunks)), min(count, len(chunks)))

    for index in picked:
        item = ask_json(chain, {"passage": strip_marker(chunks[index])[:800]}, keys)

        if not item:
            continue

        first = str(item.get("first", "")).strip()
        followup = str(item.get("followup", "")).strip()

        if len(first) < 10 or len(followup) < 5:
            continue

        rows.append({
            "first": first,
            "followup": followup,
            "video_id": video_id,
            "gold_chunk": index,
            "gold_timestamp": first_marker(chunks[index]),
        })
        print(f"    followup {video_id}: {len(rows)}/{len(picked)}")

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--multi", type=int, default=10)
    parser.add_argument("--followups", type=int, default=10)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    keys = yc.resolve_keys()

    if not keys.groq:
        raise SystemExit("GROQ_API_KEY needed.")

    dataset = common.load_dataset()
    videos = common.load_all_videos()
    big = {v: d for v, d in videos.items() if len(d["chunks"]) >= MIN_CHUNKS}

    per_video_multi = max(1, args.multi // len(big))
    per_video_follow = max(1, args.followups // len(big))

    multi, followups = [], []

    for video_id, video in big.items():
        multi += build_multi(video_id, video, per_video_multi, keys, rng)
        followups += build_followups(video_id, video, per_video_follow, keys, rng)

    glob = [
        {"question": q, "video_id": v}
        for v in big
        for q in GLOBAL_QUESTIONS
    ]

    dataset["multi_chunk"] = multi
    dataset["followups"] = followups
    dataset["global"] = glob

    with open(common.DATASET, "w", encoding="utf-8") as fh:
        json.dump(dataset, fh, indent=2, ensure_ascii=False)

    print(f"\nAdded {len(multi)} multi-chunk, {len(followups)} follow-up, "
          f"{len(glob)} whole-video cases")
    print(f"  -> {common.DATASET}")


if __name__ == "__main__":
    main()

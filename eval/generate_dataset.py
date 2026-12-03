"""Build an evaluation dataset from the videos already cached in video_data/.

Each question is generated FROM one transcript chunk, so the chunk it came
from is the known correct answer - no manual labelling. The prompt pushes for
indirect phrasing, because a question that reuses the passage's own words
flatters embedding search and makes the eval look better than the system is.

Negatives are built by pairing a question from one video with a different
video, plus a few hand-written absurd ones. A good retriever should return
very little for those.

    python eval/generate_dataset.py                 # default: 8 per video
    python eval/generate_dataset.py --per-video 20
"""

import argparse
import json
import random
import re

import common
import youtube_chatbot as yc
from langchain_core.prompts import ChatPromptTemplate

BATCH = 5          # chunks per Groq call
MIN_CHUNKS = 5     # videos smaller than this are used only as negatives
MAX_TOKENS = 700

PROMPT = ChatPromptTemplate.from_template("""
You are building a test set for a video search system.

Below are {count} numbered passages from a video transcript.

For EACH passage write ONE question that a student watching the video might
ask, which that passage - and only that passage - answers.

Rules:
- Do NOT reuse the passage's distinctive wording. Paraphrase. A question that
  copies the passage's phrases makes the test too easy to be useful.
- Ask it the way a slightly confused person would, in plain language.
- Do not mention timestamps, "the passage", "the transcript" or numbering.
- The question must be answerable from its passage alone.
- Keep each question under 20 words.

Return ONLY a JSON array of objects, no prose, no code fences:
[{{"n": 1, "question": "..."}}, {{"n": 2, "question": "..."}}]

PASSAGES:
{passages}
""")

ABSURD = [
    "What is the best recipe for chocolate sourdough bread?",
    "How do I replace the clutch on a 1998 Toyota Corolla?",
    "Which football team won the 1966 World Cup final?",
    "What is the boiling point of mercury in Fahrenheit?",
]


def strip_marker(text: str) -> str:
    return re.sub(r"^\s*\[(?:\d{1,2}:)?\d{1,2}:\d{2}\]\s*", "", text)


def first_marker(text: str):
    found = re.search(r"\[(?:\d{1,2}:)?\d{1,2}:\d{2}\]", text)
    return found.group(0) if found else None


def parse_json_array(raw: str):
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    start, end = raw.find("["), raw.rfind("]")

    if start == -1 or end == -1:
        return []

    try:
        return json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return []


def generate_for_video(video_id, video, count, keys):
    chunks = video["chunks"]

    # Spread the sample across the whole video rather than clustering at
    # the start, so retrieval is tested on the middle and end too.
    step = max(1, len(chunks) // count)
    picked = list(range(0, len(chunks), step))[:count]

    rows = []
    llm = yc.get_llm(keys.groq, MAX_TOKENS)
    chain = PROMPT | llm

    for start in range(0, len(picked), BATCH):
        group = picked[start:start + BATCH]
        passages = "\n\n".join(
            f"{n}. {strip_marker(chunks[i])[:800]}"
            for n, i in enumerate(group, start=1)
        )
        payload = {"count": len(group), "passages": passages}

        message = yc.invoke_summary_with_retry(
            chain, payload,
            budget_tokens=yc._estimate_tokens(payload, MAX_TOKENS),
        )
        items = parse_json_array(getattr(message, "content", "") or "")

        for item in items:
            try:
                idx = group[int(item["n"]) - 1]
            except (KeyError, ValueError, IndexError):
                continue

            question = str(item.get("question", "")).strip()
            if len(question) < 10:
                continue

            rows.append({
                "question": question,
                "video_id": video_id,
                "gold_chunk": idx,
                "gold_timestamp": first_marker(chunks[idx]),
            })

        print(f"    {video_id}: {len(rows)}/{len(picked)} questions")

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-video", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    random.seed(args.seed)
    keys = yc.resolve_keys()

    if not keys.groq:
        raise SystemExit("GROQ_API_KEY needed to generate questions.")

    videos = common.load_all_videos()
    big = {v: d for v, d in videos.items() if len(d["chunks"]) >= MIN_CHUNKS}
    small = [v for v, d in videos.items() if len(d["chunks"]) < MIN_CHUNKS]

    if not big:
        raise SystemExit(
            f"No cached video has {MIN_CHUNKS}+ chunks. Load a longer video first."
        )

    print(f"Generating from {len(big)} video(s): {', '.join(big)}")

    positives = []
    for video_id, video in big.items():
        positives.extend(
            generate_for_video(video_id, video, args.per_video, keys)
        )

    # Negatives: a real question aimed at the wrong video, which is a much
    # harsher test than nonsense, plus some nonsense for the floor.
    negatives = []
    video_ids = list(videos)

    for row in random.sample(positives, min(len(positives), 10)):
        others = [v for v in video_ids if v != row["video_id"]]
        if others:
            negatives.append({
                "question": row["question"],
                "video_id": random.choice(others),
                "kind": "wrong-video",
            })

    for question in ABSURD:
        for video_id in list(big)[:2]:
            negatives.append({
                "question": question,
                "video_id": video_id,
                "kind": "absurd",
            })

    dataset = {
        "positives": positives,
        "negatives": negatives,
        "videos": {v: len(d["chunks"]) for v, d in videos.items()},
    }

    with open(common.DATASET, "w", encoding="utf-8") as fh:
        json.dump(dataset, fh, indent=2, ensure_ascii=False)

    print(f"\nWrote {len(positives)} positives and {len(negatives)} negatives")
    print(f"  -> {common.DATASET}")


if __name__ == "__main__":
    main()

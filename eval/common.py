"""Shared helpers for the evaluation harness.

The harness imports the *production* retrieval code rather than reimplementing
it, so what is measured here is exactly what the app does. Question embeddings
are cached on disk: a parameter sweep re-scores the same questions hundreds of
times and must not pay the embedding cost (or the rate limit) each round.
"""

import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import youtube_chatbot as yc  # noqa: E402

DATA_DIR = os.path.join(ROOT, "video_data")
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(EVAL_DIR, "dataset.json")
CACHE = os.path.join(EVAL_DIR, ".cache")

os.makedirs(CACHE, exist_ok=True)


# ----------------------------------------------------------------- videos

def list_video_ids() -> list:
    return sorted(
        f[:-5] for f in os.listdir(DATA_DIR) if f.endswith(".json")
    )


def load_video(video_id: str) -> dict:
    """Load one cached video, embeddings included."""
    with open(os.path.join(DATA_DIR, f"{video_id}.json"), encoding="utf-8") as fh:
        data = json.load(fh)

    npy = os.path.join(DATA_DIR, f"{video_id}.npy")
    data["embeddings"] = np.load(npy) if os.path.exists(npy) else None

    return data


def load_all_videos(min_chunks: int = 1) -> dict:
    videos = {}

    for vid in list_video_ids():
        try:
            data = load_video(vid)
        except Exception as exc:
            print(f"  skipped {vid}: {exc}")
            continue

        if len(data["chunks"]) >= min_chunks:
            videos[vid] = data

    return videos


# ------------------------------------------------------- question vectors

def _cache_path(text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:40]
    return os.path.join(CACHE, f"q_{digest}.npy")


def embed_questions(questions: list, keys=None) -> dict:
    """Embed questions, reusing anything already on disk.

    Returns {question: vector}.
    """
    keys = keys or yc.resolve_keys()
    vectors = {}
    missing = []

    for q in questions:
        path = _cache_path(q)
        if os.path.exists(path):
            vectors[q] = np.load(path)
        else:
            missing.append(q)

    if missing:
        print(f"  embedding {len(missing)} new question(s)...")
        fresh = yc.embed_texts(missing, "RETRIEVAL_QUERY", keys=keys)
        for q, vec in zip(missing, fresh):
            np.save(_cache_path(q), vec)
            vectors[q] = vec

    return vectors


# ------------------------------------------------------------- retrieval

def rank_and_select(video, question, qvec, params):
    """Score one question against one video using the production logic.

    Returns (ranked_indices_best_first, selected_indices, semantic_scores).
    """
    chunks = video["chunks"]
    semantic = video["embeddings"] @ qvec if video["embeddings"] is not None else None

    # One shared ranking function, so the harness cannot measure something
    # the live app does not do.
    scores = yc.score_chunks(question, chunks, semantic, params)
    ranked = [int(i) for i in np.argsort(-scores)]
    selected = yc.select_indices(scores, semantic, len(chunks), params)

    return ranked, selected, semantic


# --------------------------------------------------------------- dataset

def load_dataset() -> dict:
    if not os.path.exists(DATASET):
        raise SystemExit(
            "No dataset.json yet. Run:  python eval/generate_dataset.py"
        )

    with open(DATASET, encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------- results
# Every run is appended to results.json and rendered into RESULTS.md, so a
# change can be compared against previous runs instead of a memory of them.

RESULTS_JSON = os.path.join(EVAL_DIR, "results.json")
RESULTS_MD = os.path.join(EVAL_DIR, "RESULTS.md")

PARAM_FIELDS = ("semantic_weight", "lexical_weight", "score_floor",
                "min_semantic", "neighbour_radius", "expand_top_n",
                "max_chunks", "k", "rerank", "rerank_depth",
                "rerank_weight", "phrase_weight")


def params_dict(params) -> dict:
    return {name: getattr(params, name) for name in PARAM_FIELDS}


def load_results() -> list:
    if not os.path.exists(RESULTS_JSON):
        return []

    try:
        with open(RESULTS_JSON, encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return []


def save_result(record: dict) -> dict:
    """Append one run and rewrite the Markdown summary."""
    from datetime import datetime

    record = dict(record)
    record.setdefault("at", datetime.now().isoformat(timespec="seconds"))

    results = load_results()
    results.append(record)

    with open(RESULTS_JSON, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    write_markdown(results)

    return record


def _changed_params(current: dict, previous: dict) -> str:
    """What differs from the run before, so a row explains itself."""
    if previous is None:
        return "first run"

    diffs = [
        f"{name} {previous.get(name)}->{value}"
        for name, value in current.items()
        if previous.get(name) != value
    ]

    return ", ".join(diffs) if diffs else "same settings"


def write_markdown(results: list) -> None:
    lines = [
        "# Evaluation results",
        "",
        "Appended by `python eval/run_eval.py`. Newest first.",
        "",
        "`chunks` is how much context the model receives; `neg chunks` is how",
        "much it receives for a question the video does not answer, where",
        "lower is better. `ts valid` is the share of cited timestamps that",
        "really appeared in the retrieved text (`--answers` runs only).",
        "",
        "| when | label | questions | hit | recall@3 | MRR | chunks | neg chunks | ts valid | changed |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for index in range(len(results) - 1, -1, -1):
        row = results[index]
        metrics = row.get("metrics", {})
        previous = results[index - 1].get("params") if index > 0 else None
        changed = _changed_params(row.get("params", {}), previous)

        ts = row.get("timestamps")
        ts_cell = "-"
        if ts and ts.get("cited"):
            ts_cell = f"{ts['valid'] / ts['cited']:.0%} ({ts['cited']})"

        lines.append(
            f"| {row.get('at', '')[:16].replace('T', ' ')} "
            f"| {row.get('label', '')} "
            f"| {metrics.get('n', '')} "
            f"| {metrics.get('hit', 0):.0%} "
            f"| {metrics.get('recall@3', 0):.0%} "
            f"| {metrics.get('mrr', 0):.3f} "
            f"| {metrics.get('chunks', 0):.1f} "
            f"| {metrics.get('neg_chunks', 0):.1f} "
            f"| {ts_cell} "
            f"| {changed} |"
        )

    if results:
        latest = results[-1].get("params", {})
        lines += [
            "",
            "## Settings in the latest run",
            "",
            "```",
            *(f"{name:18} = {value}" for name, value in latest.items()),
            "```",
        ]

    with open(RESULTS_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

"""Scoring for the harder case types in dataset.json.

Imported by run_eval.py. Kept separate because these measure different
things from plain single-chunk retrieval.
"""

import numpy as np

import common
import youtube_chatbot as yc


def collect_questions(dataset) -> list:
    """Every string that needs embedding, including the query variants the
    follow-up comparison needs."""
    out = []

    for row in dataset.get("multi_chunk", []):
        out.append(row["question"])

    for row in dataset.get("followups", []):
        out.append(row["first"])
        out.append(row["followup"])
        out.append(yc.build_search_query(row["followup"],
                                         [{"role": "user", "content": row["first"]}]))
        out.append(f"{row['first']} {row['followup']}".strip())

    for row in dataset.get("global", []):
        out.append(row["question"])

    return out


def _selected(videos, vectors, video_id, query, params):
    video = videos[video_id]
    _, selected, _ = common.rank_and_select(video, query, vectors[query], params)
    return selected


def multi_chunk(dataset, videos, vectors, params):
    rows = dataset.get("multi_chunk", [])
    if not rows:
        return None

    both = any_hit = 0
    sizes = []

    for row in rows:
        selected = _selected(videos, vectors, row["video_id"],
                             row["question"], params)
        gold = set(row["gold_chunks"])
        found = gold & set(selected)

        both += len(found) == len(gold)
        any_hit += len(found) > 0
        sizes.append(len(selected))

    n = len(rows)
    return {
        "n": n,
        "both": both / n,
        "any": any_hit / n,
        "chunks": float(np.mean(sizes)),
    }


def followups(dataset, videos, vectors, params):
    """Does the follow-up still find the right passage?

    Four conditions, to separate the problem from the current fix:
      alone    - the follow-up text on its own (what a naive system does)
      current  - production build_search_query (length-based heuristic)
      concat   - always prepend the previous question
      oracle   - the standalone question, i.e. perfect rewriting
    """
    rows = dataset.get("followups", [])
    if not rows:
        return None

    scores = {"alone": 0, "current": 0, "concat": 0, "oracle": 0}
    triggered = 0

    for row in rows:
        history = [{"role": "user", "content": row["first"]}]
        current_q = yc.build_search_query(row["followup"], history)
        triggered += current_q != row["followup"]

        variants = {
            "alone": row["followup"],
            "current": current_q,
            "concat": f"{row['first']} {row['followup']}".strip(),
            "oracle": row["first"],
        }

        for name, query in variants.items():
            selected = _selected(videos, vectors, row["video_id"], query, params)
            scores[name] += row["gold_chunk"] in selected

    n = len(rows)
    return {
        "n": n,
        "triggered": triggered / n,
        **{name: value / n for name, value in scores.items()},
    }


def _span(selected, total):
    """How much of the video's timeline the selection reaches across.

    Coverage by count says how many chunks were sent; span says whether they
    came from the whole video or one corner of it. An overview needs both.
    """
    if not selected or total <= 1:
        return 0.0

    return (max(selected) - min(selected)) / (total - 1)


def global_questions(dataset, videos, vectors, params):
    """Whole-video questions ("main themes?") that plain retrieval cannot serve.

    There is no single right chunk, so two things are measured: how much of
    the video is sent, and how far across it the selection reaches. Routing
    should raise both.
    """
    rows = dataset.get("global", [])
    if not rows:
        return None

    coverage, spans, sizes, routed = [], [], [], 0

    for row in rows:
        video = videos[row["video_id"]]
        total = len(video["chunks"])

        if yc.is_global_question(row["question"]):
            selected = yc.overview_indices(total)
            routed += 1
        else:
            selected = _selected(videos, vectors, row["video_id"],
                                 row["question"], params)

        coverage.append(len(selected) / total if total else 0)
        spans.append(_span(selected, total))
        sizes.append(len(selected))

    n = len(rows)
    return {
        "n": n,
        "routed": routed / n,
        "coverage": float(np.mean(coverage)),
        "span": float(np.mean(spans)),
        "chunks": float(np.mean(sizes)),
    }


def routing_accuracy(dataset):
    """How often the detector fires when it should not.

    A false positive is worse than a miss: a specific question answered from
    an evenly spaced sample gets a vague answer instead of a precise one.
    """
    should_fire = [r["question"] for r in dataset.get("global", [])]

    should_not = [r["question"] for r in dataset.get("positives", [])]
    should_not += [r["question"] for r in dataset.get("multi_chunk", [])]
    should_not += [r["followup"] for r in dataset.get("followups", [])]
    should_not += [r["first"] for r in dataset.get("followups", [])]

    caught = sum(yc.is_global_question(q) for q in should_fire)
    false_pos = [q for q in should_not if yc.is_global_question(q)]

    return {
        "recall": caught / len(should_fire) if should_fire else 0.0,
        "n_global": len(should_fire),
        "false_positives": len(false_pos),
        "n_specific": len(should_not),
        "examples": false_pos[:5],
    }


def report(dataset, videos, vectors, params):
    out = {}

    multi = multi_chunk(dataset, videos, vectors, params)
    if multi:
        out["multi_chunk"] = multi
        print(f"\nMULTI-CHUNK  ({multi['n']} questions needing two passages)")
        print(f"  both passages sent                  : {multi['both']:.0%}")
        print(f"  at least one sent                   : {multi['any']:.0%}")
        print(f"  mean chunks sent                    : {multi['chunks']:.1f}")

    follow = followups(dataset, videos, vectors, params)
    if follow:
        out["followups"] = follow
        print(f"\nFOLLOW-UPS  ({follow['n']} two-turn exchanges)"
              f"   gold chunk found:")
        print(f"  follow-up alone (no history)        : {follow['alone']:.0%}")
        print(f"  current heuristic                   : {follow['current']:.0%}")
        print(f"  always prepend previous question    : {follow['concat']:.0%}")
        print(f"  oracle (perfect rewrite)            : {follow['oracle']:.0%}")
        print(f"  heuristic actually fired on         : {follow['triggered']:.0%}"
              f" of follow-ups")

    glob = global_questions(dataset, videos, vectors, params)
    if glob:
        out["global"] = glob
        print(f"\nWHOLE-VIDEO QUESTIONS  ({glob['n']} of them)")
        print(f"  routed to whole-video sampling      : {glob['routed']:.0%}")
        print(f"  mean chunks sent                    : {glob['chunks']:.1f}")
        print(f"  share of the video covered          : {glob['coverage']:.1%}")
        print(f"  span across the timeline            : {glob['span']:.0%}"
              f"   <- 100% means start to end")

    routing = routing_accuracy(dataset)
    if routing["n_global"]:
        out["routing"] = routing
        print(f"\nROUTING DETECTOR")
        print(f"  whole-video questions caught        : {routing['recall']:.0%}"
              f" ({routing['n_global']})")
        print(f"  specific questions wrongly routed   : "
              f"{routing['false_positives']}/{routing['n_specific']}")
        for q in routing["examples"]:
            print(f"      false positive: {q[:68]}")

    return out

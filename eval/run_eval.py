"""Measure retrieval quality against eval/dataset.json.

Retrieval metrics cost nothing and run in seconds: question embeddings are
cached, so this is pure numpy afterwards.

    python eval/run_eval.py
    python eval/run_eval.py --answers      # also check answers (uses Groq)
"""

import argparse
import re

import numpy as np

import common
import groundedness
import hard_cases
import youtube_chatbot as yc

MARKER = re.compile(r"\[(?:\d{1,2}:)?\d{1,2}:\d{2}\]")


def evaluate_retrieval(dataset, videos, vectors, params, verbose=False):
    positives = dataset["positives"]
    negatives = dataset["negatives"]

    ranks, hits, sizes = [], [], []
    misses = []

    for row in positives:
        video = videos[row["video_id"]]
        ranked, selected, _ = common.rank_and_select(
            video, row["question"], vectors[row["question"]], params
        )

        gold = row["gold_chunk"]
        rank = ranked.index(gold) + 1 if gold in ranked else 10 ** 6

        ranks.append(rank)
        hits.append(gold in selected)
        sizes.append(len(selected))

        if gold not in selected:
            misses.append((row, rank, selected))

    neg_sizes = []
    for row in negatives:
        video = videos[row["video_id"]]
        _, selected, _ = common.rank_and_select(
            video, row["question"], vectors[row["question"]], params
        )
        neg_sizes.append(len(selected))

    n = len(positives)
    result = {
        "n": n,
        "hit":      sum(hits) / n if n else 0.0,
        "recall@1": sum(r <= 1 for r in ranks) / n if n else 0.0,
        "recall@3": sum(r <= 3 for r in ranks) / n if n else 0.0,
        "recall@5": sum(r <= 5 for r in ranks) / n if n else 0.0,
        "mrr":      sum(1.0 / r for r in ranks) / n if n else 0.0,
        "chunks":   float(np.mean(sizes)) if sizes else 0.0,
        "neg_chunks": float(np.mean(neg_sizes)) if neg_sizes else 0.0,
    }

    if verbose and misses:
        print("\n  Misses (gold chunk not sent to the model):")
        for row, rank, selected in misses[:8]:
            print(f"    rank {rank if rank < 10**6 else '-':>4}  "
                  f"gold {row['gold_chunk']:>3}  sent {selected}")
            print(f"          {row['question'][:88]}")

    return result


def check_timestamps(dataset, videos, vectors, params, limit=8):
    """Does the model only cite timestamps that were actually in its context?

    Pure string matching against the retrieved chunks - no judge model, no
    extra cost beyond generating the answers themselves.
    """
    keys = yc.resolve_keys()
    if not keys.groq:
        print("  (skipped: no Groq key)")
        return None

    rows = dataset["positives"][:limit]
    cited = invented = 0
    answers_without_times = 0

    for row in rows:
        video = videos[row["video_id"]]
        _, selected, _ = common.rank_and_select(
            video, row["question"], vectors[row["question"]], params
        )
        context_times = set()
        for i in selected:
            context_times.update(MARKER.findall(video["chunks"][i]))

        try:
            answer = yc.ask_question(
                row["video_id"], row["question"], "English", keys=keys
            )
        except Exception as exc:
            print(f"    call failed: {str(exc)[:70]}")
            continue

        answer_times = MARKER.findall(answer)

        if not answer_times:
            answers_without_times += 1
            continue

        for t in answer_times:
            if t in context_times:
                cited += 1
            else:
                invented += 1
                print(f"    INVENTED {t} - not in the retrieved chunks")
                print(f"      q: {row['question'][:70]}")

    total = cited + invented
    rate = cited / total if total else 1.0
    print(f"\n  timestamps cited      : {total}")
    print(f"  valid (in context)    : {cited}  ({rate:.0%})")
    print(f"  invented              : {invented}")
    print(f"  answers with no time  : {answers_without_times}/{len(rows)}")

    return {
        "cited": total,
        "valid": cited,
        "invented": invented,
        "answers_without_times": answers_without_times,
        "answers_checked": len(rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grounded", action="store_true",
                        help="judge whether answers are supported by the "
                             "retrieved text, and whether unanswerable "
                             "questions are declined (uses Groq)")
    parser.add_argument("--answers", action="store_true",
                        help="also generate answers and check cited timestamps")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--label", default="",
                        help="short note describing this run, e.g. 'floor 0.75'")
    parser.add_argument("--no-save", action="store_true",
                        help="do not append to eval/results.json")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="override a retrieval parameter, e.g. --set k=6 "
                             "(repeatable). Lets an old configuration be "
                             "re-measured for comparison.")
    args = parser.parse_args()

    dataset = common.load_dataset()
    videos = common.load_all_videos()

    questions = [r["question"] for r in dataset["positives"]]
    questions += [r["question"] for r in dataset["negatives"]]
    questions += hard_cases.collect_questions(dataset)
    vectors = common.embed_questions(sorted(set(questions)))

    overrides = {}
    for item in args.set:
        name, _, value = item.partition("=")
        name = name.strip()

        if name not in common.PARAM_FIELDS:
            raise SystemExit(
                f"Unknown parameter {name!r}. "
                f"Choose from: {', '.join(common.PARAM_FIELDS)}"
            )

        value = value.strip()

        if value.lower() in ("true", "false"):
            overrides[name] = value.lower() == "true"
        else:
            overrides[name] = float(value) if "." in value else int(value)

    params = yc.RetrievalParams(**overrides) if overrides else yc.DEFAULT_PARAMS
    print(f"\nParameters: {params}")

    result = evaluate_retrieval(dataset, videos, vectors, params,
                                verbose=args.verbose)

    print(f"\nRETRIEVAL  ({result['n']} questions over "
          f"{len(dataset['videos'])} videos)")
    print(f"  hit rate (gold chunk actually sent) : {result['hit']:.0%}")
    print(f"  recall@1                            : {result['recall@1']:.0%}")
    print(f"  recall@3                            : {result['recall@3']:.0%}")
    print(f"  recall@5                            : {result['recall@5']:.0%}")
    print(f"  MRR                                 : {result['mrr']:.3f}")
    print(f"  mean chunks sent                    : {result['chunks']:.1f}")
    print(f"  mean chunks sent (negatives)        : {result['neg_chunks']:.1f}"
          f"   <- lower is better")

    hard = hard_cases.report(dataset, videos, vectors, params)

    timestamps = None
    if args.answers:
        print("\nANSWER CHECK (timestamp validity)")
        timestamps = check_timestamps(dataset, videos, vectors, params)

    grounded = refusals = None

    if args.grounded:
        print("\nGROUNDEDNESS  (is the answer supported by the context?)")
        grounded = groundedness.check_groundedness(
            dataset, videos, vectors, params
        )

        print("\nREFUSALS  (questions the video does not answer)")
        refusals = groundedness.check_refusals(
            dataset, videos, vectors, params
        )

    if args.no_save:
        return

    record = common.save_result({
        "label": args.label,
        "params": common.params_dict(params),
        "metrics": result,
        "timestamps": timestamps,
        "grounded": grounded,
        "refusals": refusals,
        "hard_cases": hard,
        "videos": dataset.get("videos", {}),
    })

    history = common.load_results()
    print(f"\nSaved run #{len(history)} to eval/results.json")
    print(f"  summary table -> eval/RESULTS.md")

    if len(history) > 1:
        before = history[-2]["metrics"]
        print("\n  vs previous run:")
        for key, fmt in (("hit", "{:.0%}"), ("mrr", "{:.3f}"),
                         ("chunks", "{:.1f}"), ("neg_chunks", "{:.1f}")):
            old_v, new_v = before.get(key, 0), result[key]
            arrow = "=" if abs(new_v - old_v) < 1e-9 else ("up" if new_v > old_v else "down")
            print(f"    {key:12} {fmt.format(old_v):>7} -> {fmt.format(new_v):>7}  {arrow}")


if __name__ == "__main__":
    main()

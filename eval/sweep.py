"""Try parameter combinations and report which actually wins.

Free and fast: question embeddings are cached, so each combination is just
numpy over score vectors. No LLM calls, no quota.

    python eval/sweep.py
    python eval/sweep.py --top 15
"""

import argparse
import itertools

import common
import youtube_chatbot as yc
from run_eval import evaluate_retrieval

GRID = {
    "semantic_weight": [1.0, 0.85, 0.7, 0.5],
    "score_floor":     [0.5, 0.6, 0.75, 0.85],
    "min_semantic":    [0.25, 0.45, 0.55, 0.65],
    "neighbour_radius": [0, 1],
    "k":               [4, 6, 8],
}


def score(result):
    """One number to rank by.

    Finding the answer matters most; sending less noise matters second.
    The negatives term is what pushes the floor to actually fire when the
    video does not answer the question.
    """
    return (
        result["hit"] * 2.0
        + result["mrr"]
        - result["chunks"] * 0.02
        - result["neg_chunks"] * 0.05
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=12)
    args = parser.parse_args()

    dataset = common.load_dataset()
    videos = common.load_all_videos()

    questions = [r["question"] for r in dataset["positives"]]
    questions += [r["question"] for r in dataset["negatives"]]
    vectors = common.embed_questions(sorted(set(questions)))

    names = list(GRID)
    combos = list(itertools.product(*(GRID[n] for n in names)))
    print(f"Trying {len(combos)} combinations on {len(dataset['positives'])} "
          f"questions...\n")

    rows = []
    for values in combos:
        kwargs = dict(zip(names, values))
        kwargs["lexical_weight"] = round(1.0 - kwargs["semantic_weight"], 3)
        params = yc.RetrievalParams(**kwargs)
        result = evaluate_retrieval(dataset, videos, vectors, params)
        rows.append((score(result), kwargs, result))

    rows.sort(key=lambda r: -r[0])

    header = (f"{'score':>6} {'hit':>5} {'mrr':>6} {'chunks':>7} {'neg':>5}  "
              f"{'sem':>4} {'floor':>6} {'minsem':>7} {'rad':>4} {'k':>3}")
    print(header)
    print("-" * len(header))

    for total, kwargs, result in rows[:args.top]:
        print(f"{total:6.3f} {result['hit']:5.0%} {result['mrr']:6.3f} "
              f"{result['chunks']:7.1f} {result['neg_chunks']:5.1f}  "
              f"{kwargs['semantic_weight']:4} {kwargs['score_floor']:6} "
              f"{kwargs['min_semantic']:7} {kwargs['neighbour_radius']:4} "
              f"{kwargs['k']:3}")

    # Where the current settings land
    current = yc.DEFAULT_PARAMS
    current_result = evaluate_retrieval(dataset, videos, vectors, current)
    current_score = score(current_result)
    rank = sum(1 for r in rows if r[0] > current_score) + 1

    print(f"\nCurrent settings rank {rank} of {len(rows)}  "
          f"(score {current_score:.3f}, hit {current_result['hit']:.0%}, "
          f"mrr {current_result['mrr']:.3f}, "
          f"chunks {current_result['chunks']:.1f}, "
          f"neg {current_result['neg_chunks']:.1f})")

    best_score, best_kwargs, best_result = rows[0]
    if rank > 1:
        print("\nBest found:")
        for key, value in best_kwargs.items():
            print(f"    {key:18} = {value}")
        print(f"  hit {best_result['hit']:.0%} | mrr {best_result['mrr']:.3f} "
              f"| chunks {best_result['chunks']:.1f} "
              f"| neg {best_result['neg_chunks']:.1f}")


if __name__ == "__main__":
    main()

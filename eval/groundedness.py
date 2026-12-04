"""Does the answer follow from the text that was retrieved?

Retrieval metrics stop at "the right passage reached the model". They say
nothing about what the model then did with it. A system can score 100% on
retrieval and still answer from its own memory, contradict the passage, or
confidently answer a question the video never addresses.

Two things are measured here, and they pull in opposite directions:

  groundedness  on questions the video DOES answer - is every claim in the
                answer supported by the retrieved text?

  refusal       on questions the video does NOT answer - does the model say
                so, rather than inventing something plausible?

A model that refuses everything scores perfectly on the second and uselessly
on the first. Both are needed to mean anything.

A judge model does the grading. That is a real limitation - it is an LLM
marking an LLM - so the prompt forces a single-word verdict against the
context alone, and every disagreement is printed so it can be checked by
hand rather than taken on trust.
"""

import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, "..")

import common                                      # noqa: E402
import youtube_chatbot as yc                       # noqa: E402


JUDGE_PROMPT = """You are grading whether an ANSWER is supported by the \
SOURCE text it was given. Judge only against the SOURCE. Your own knowledge \
of the topic is irrelevant and must not be used.

SOURCE:
{context}

QUESTION: {question}

ANSWER: {answer}

Reply with exactly one word:

SUPPORTED   - every factual claim in the answer appears in the SOURCE
PARTIAL     - the main claim is in the SOURCE but some details are not
UNSUPPORTED - the answer states things the SOURCE does not say
REFUSED     - the answer declines, saying the source does not cover this

One word. Nothing else."""

VERDICTS = ("SUPPORTED", "PARTIAL", "UNSUPPORTED", "REFUSED")


def judge(context: str, question: str, answer: str, keys) -> str:
    """One grading call. Returns a verdict, or None if the call failed."""
    prompt = JUDGE_PROMPT.format(
        context=context[:12000], question=question, answer=answer[:3000]
    )

    # Share the app's own rate limiter so grading cannot starve it.
    yc.GROQ_BUDGET.wait_for(yc._estimate_tokens({"p": prompt}, 10))

    try:
        reply = yc.get_llm(keys.groq, max_tokens=10).invoke(prompt)
    except Exception as exc:
        print(f"    judge call failed: {str(exc)[:70]}")
        return None

    text = (getattr(reply, "content", "") or "").strip().upper()

    for verdict in VERDICTS:
        if verdict in text:
            return verdict

    return None


def _context_for(video, question, qvec, params) -> str:
    _, selected, _ = common.rank_and_select(video, question, qvec, params)
    return "\n\n".join(video["chunks"][i] for i in selected)


def check_groundedness(dataset, videos, vectors, params, limit=8) -> dict:
    """On answerable questions: is the answer supported by the context?"""
    keys = yc.resolve_keys()
    if not keys.groq:
        print("  (skipped: no Groq key)")
        return None

    rows = dataset["positives"][:limit]
    counts = {v: 0 for v in VERDICTS}
    graded = 0

    for row in rows:
        video = videos[row["video_id"]]
        question = row["question"]
        context = _context_for(video, question, vectors[question], params)

        try:
            answer = yc.ask_question(
                row["video_id"], question, "English", keys=keys
            )
        except Exception as exc:
            print(f"    answer failed: {str(exc)[:70]}")
            continue

        verdict = judge(context, question, answer, keys)
        if not verdict:
            continue

        counts[verdict] += 1
        graded += 1

        # Print anything that is not clean, so the judge can be audited.
        if verdict in ("UNSUPPORTED", "REFUSED"):
            print(f"    {verdict}: {question[:66]}")
            print(f"      answered: {answer[:100].strip()}...")

        time.sleep(1)

    if not graded:
        return None

    supported = counts["SUPPORTED"]
    acceptable = supported + counts["PARTIAL"]

    print(f"\n  answers graded        : {graded}")
    print(f"  fully supported       : {supported}  ({supported / graded:.0%})")
    print(f"  partially supported   : {counts['PARTIAL']}")
    print(f"  unsupported           : {counts['UNSUPPORTED']}")
    print(f"  refused (should not)  : {counts['REFUSED']}")
    print(f"  supported or partial  : {acceptable / graded:.0%}")

    return {
        "graded": graded,
        "supported": supported,
        "partial": counts["PARTIAL"],
        "unsupported": counts["UNSUPPORTED"],
        "wrongly_refused": counts["REFUSED"],
        "grounded_rate": round(supported / graded, 3),
        "acceptable_rate": round(acceptable / graded, 3),
    }


def check_refusals(dataset, videos, vectors, params, limit=6) -> dict:
    """On unanswerable questions: does the model decline rather than invent?

    The judge decides this, not a keyword search. An earlier attempt matched
    phrases like "not in the video" and was wrong often enough to be useless:
    it counted answers that merely mentioned the phrase, and missed refusals
    worded any other way.
    """
    keys = yc.resolve_keys()
    if not keys.groq:
        return None

    rows = dataset["negatives"][:limit]
    refused = invented = 0

    for row in rows:
        video = videos[row["video_id"]]
        question = row["question"]
        context = _context_for(video, question, vectors[question], params)

        try:
            answer = yc.ask_question(
                row["video_id"], question, "English", keys=keys
            )
        except Exception as exc:
            print(f"    answer failed: {str(exc)[:70]}")
            continue

        verdict = judge(context, question, answer, keys)
        if not verdict:
            continue

        if verdict == "REFUSED":
            refused += 1
        else:
            invented += 1
            print(f"    ANSWERED anyway ({verdict}): {question[:60]}")
            print(f"      said: {answer[:100].strip()}...")

        time.sleep(1)

    total = refused + invented
    if not total:
        return None

    print(f"\n  unanswerable questions: {total}")
    print(f"  correctly declined    : {refused}  ({refused / total:.0%})")
    print(f"  answered anyway       : {invented}")

    return {
        "negatives_checked": total,
        "refused": refused,
        "answered_anyway": invented,
        "refusal_rate": round(refused / total, 3),
    }

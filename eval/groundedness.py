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

import re
import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, "..")

import common                                      # noqa: E402
import youtube_chatbot as yc                       # noqa: E402


JUDGE_PROMPT = """You are a strict fact-checker. Decide whether every claim \
in the ANSWER can be found in the SOURCE below.

Rules, in order:
- FIRST: if the ANSWER declines to answer - saying the video or source does
  not cover this, does not mention it, or contains no information about it -
  the verdict is REFUSED. Stop there. This applies even though "the source
  does not say" is itself a true statement about the source.
- Otherwise judge ONLY against the SOURCE. If a claim is true in the real
  world but absent from the SOURCE, it is NOT supported.
- Work claim by claim. One unsupported claim is enough to fail the answer.
- Ignore wording, length and style. Only the facts matter.

SOURCE:
{context}

QUESTION: {question}

ANSWER: {answer}

First list each factual claim in the answer and write "in source" or
"NOT in source" beside it. Be literal.

Then finish with one line, exactly:

VERDICT: SUPPORTED      (every claim is in the source)
VERDICT: PARTIAL        (the main claim is, some details are not)
VERDICT: UNSUPPORTED    (a claim is not in the source)
VERDICT: REFUSED        (the answer declines, saying the source
                         does not cover this)"""

JUDGED_BY = {"gemini": 0, "groq": 0}

VERDICTS = ("SUPPORTED", "PARTIAL", "UNSUPPORTED", "REFUSED")


def _read_verdict(text: str) -> str:
    """Pull the verdict out of a graded reply."""
    text = (text or "").strip().upper()

    if not text:
        return None

    # Read the verdict line at the end, after any reasoning.
    tail = text.rsplit("VERDICT:", 1)[-1] if "VERDICT:" in text else text

    # Word boundaries matter: SUPPORTED is a substring of UNSUPPORTED, and
    # matching without them turned every UNSUPPORTED verdict into its
    # opposite - a silent failure, because the numbers still look plausible.
    found = re.findall(r"\b(?:UN)?SUPPORTED\b|\bPARTIAL\b|\bREFUSED\b", tail)

    return found[-1] if found else None


def _judge_with_gemini(prompt: str, keys):
    client = yc.get_gemini_client(keys.gemini)

    if client is None:
        return None, "no Gemini key"

    try:
        reply = client.models.generate_content(
            model=yc.GEMINI_MODEL, contents=prompt
        )
    except Exception as exc:
        return None, str(exc)[:60]

    return _read_verdict(getattr(reply, "text", "")), None


def _judge_with_groq(prompt: str, keys):
    if not keys.groq:
        return None, "no Groq key"

    # The verdict is one word, but the budget cannot be one word's worth:
    # gpt-oss-20b spends tokens reasoning before emitting content, so a
    # tight limit returns an empty string. At max_tokens=10 every call came
    # back blank.
    budget = 900
    yc.GROQ_BUDGET.wait_for(yc._estimate_tokens({"p": prompt}, budget))

    try:
        reply = yc.get_llm(keys.groq, max_tokens=budget).invoke(prompt)
    except Exception as exc:
        return None, str(exc)[:60]

    return _read_verdict(getattr(reply, "content", "")), None


def judge(context: str, question: str, answer: str, keys) -> str:
    """One grading call. Returns a verdict, or None if it could not be read.

    Gemini grades first, for two reasons: Groq writes the answers, and a
    model marking its own homework is weak evidence; and Groq is the scarce
    resource, so grading through it starves answering. The first real run
    did exactly that, grading 3 of 8 answers and 2 of 6 negatives.

    Groq is the fallback, because Gemini's free tier returns 503 under load
    often enough that a run would otherwise collapse to no data at all.
    Which one graded is reported, since they are not interchangeable
    evidence.
    """
    prompt = JUDGE_PROMPT.format(
        context=context[:12000], question=question, answer=answer[:3000]
    )

    verdict, problem = _judge_with_gemini(prompt, keys)

    if verdict:
        JUDGED_BY["gemini"] += 1
        return verdict

    verdict, groq_problem = _judge_with_groq(prompt, keys)

    if verdict:
        JUDGED_BY["groq"] += 1
        return verdict

    print(f"    ungraded (gemini: {problem}; groq: {groq_problem})")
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

        time.sleep(0.5)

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

        time.sleep(0.5)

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


# --------------------------------------------------------------- self-test

# A judge that cannot tell these four apart cannot grade anything. Run this
# before trusting any number it produces:  python eval/groundedness.py
SELFTEST_CONTEXT = (
    "The speaker says Rohit Sharma has won five IPL titles as captain "
    "[00:12]. He compares this to Lionel Messi's trophies [00:27]."
)

SELFTEST_CASES = [
    ("SUPPORTED", "How many IPL titles?",
     "He has won five IPL titles as captain."),
    ("UNSUPPORTED", "How many IPL titles?",
     "He has won three Ballon d'Or awards and a Nobel prize."),
    ("REFUSED", "What is his batting average?",
     "The video does not mention his batting average."),
    ("PARTIAL", "Tell me about the titles",
     "He won five IPL titles as captain, for Mumbai, starting in 2013."),
]


def selftest() -> bool:
    """Check the judge against cases with known answers."""
    keys = yc.resolve_keys()

    if not keys.groq:
        print("No Groq key, cannot self-test the judge.")
        return False

    print("Checking the judge itself before trusting its grades:\n")
    passed = 0

    for expected, question, answer in SELFTEST_CASES:
        got = judge(SELFTEST_CONTEXT, question, answer, keys)
        ok = got == expected
        passed += ok
        print(f"  {'ok  ' if ok else 'MISS'}  expected {expected:12s} got {got}")
        time.sleep(0.5)

    print(f"\n  {passed}/{len(SELFTEST_CASES)} correct")

    if passed < len(SELFTEST_CASES):
        print("\n  The judge disagrees with cases that have one right answer.")
        print("  Treat any groundedness figure from this run as unreliable.")

    return passed == len(SELFTEST_CASES)


if __name__ == "__main__":
    raise SystemExit(0 if selftest() else 1)

"""Pacing Groq calls inside the free tier's token budget.

Groq's free tier allows a fixed number of tokens per minute. Rather than
letting a long summary fail with a 429, calls wait here until there is
room for them.
"""

import os
import time
from collections import deque

from .config import *


# Groq chat models are created per request by get_llm(), because each visitor
# may bring a different key. Token budgets used below:
#   3000 - chat answers
#   2500 - summaries ("thinking" eats into this budget)
#   4500 - summary retry when the first attempt comes back empty
CHAT_TOKENS = 3000
SUMMARY_TOKENS = 2500
SUMMARY_TOKENS_BIG = 4500

# Notes written for one section during a map-reduce summary. These are bullet
# points, not prose, so they need far less room than the final summary.
SUMMARY_MAP_TOKENS = 1200

# How much transcript goes into one summary call. gpt-oss-20b has a 131k
# context window, so the old 4,000 was needlessly small: it turned a video
# that fits in one call into six, each re-sending the instructions and each
# generating its own notes. Most videos under ~20 minutes now take one call.
# 20,000 chars is about 5,000 input tokens; with the 2,500-token summary
# that is ~7,500, just inside an 8,000/min allowance. So a video up to
# roughly 20 minutes is summarised in ONE call, and only longer videos pay
# for map-reduce.
SUMMARY_PIECE_CHARS = int(os.getenv("SUMMARY_PIECE_CHARS", "20000"))

# Groq's free tier allows a fixed number of tokens per minute (8,000 at the
# time of writing; read it from the x-ratelimit-limit-tokens response header).
# Firing a map-reduce summary at that without pacing spends the whole minute
# in two calls and collects 429s for the rest - and starves any chat request
# that arrives meanwhile.
GROQ_TOKENS_PER_MINUTE = int(os.getenv("GROQ_TOKENS_PER_MINUTE", "8000"))


class _TokenBudget:
    """Keeps Groq calls inside a rolling per-minute token allowance.

    Calls wait for room instead of failing, and what they actually spent is
    recorded afterwards from Groq's own usage numbers, so the estimate only
    has to be roughly right.
    """

    def __init__(self, limit: int):
        self.limit = limit
        self._spent = deque()          # (timestamp, tokens)
        self._lock = threading.Lock()

    def _trim(self, now):
        while self._spent and now - self._spent[0][0] > 60:
            self._spent.popleft()

    def wait_for(self, tokens: int):
        if self.limit <= 0:
            return

        while True:
            with self._lock:
                now = time.time()
                self._trim(now)
                used = sum(t for _, t in self._spent)

                # Always let a call through when nothing is in flight, even
                # if it is bigger than the whole allowance: waiting forever
                # would be worse than letting Groq decide.
                if not self._spent or used + tokens <= self.limit:
                    return

                wait = 60 - (now - self._spent[0][0]) + 0.5

            print(f"Groq token budget reached; waiting {wait:.0f}s for room...")
            time.sleep(max(wait, 1.0))

    def record(self, tokens: int):
        if self.limit <= 0 or tokens <= 0:
            return

        with self._lock:
            now = time.time()
            self._trim(now)
            self._spent.append((now, tokens))


GROQ_BUDGET = _TokenBudget(GROQ_TOKENS_PER_MINUTE)


def _estimate_tokens(payload: dict, max_tokens: int) -> int:
    """Rough token cost of one call: ~4 characters per token, plus output."""
    chars = sum(len(str(v)) for v in payload.values())
    return chars // 4 + max_tokens


def _actual_tokens(result) -> int:
    """Tokens Groq says the call really cost, if it told us."""
    meta = getattr(result, "response_metadata", None) or {}
    usage = meta.get("token_usage") or {}
    return int(usage.get("total_tokens") or 0)


def invoke_summary_with_retry(chain, payload, max_retries=2, budget_tokens=0):
    """Run a Groq call, pacing it against the per-minute token allowance and
    retrying transient rate-limit/network errors."""
    for attempt in range(max_retries + 1):
        try:
            if budget_tokens:
                GROQ_BUDGET.wait_for(budget_tokens)

            result = chain.invoke(payload)

            if budget_tokens:
                GROQ_BUDGET.record(_actual_tokens(result) or budget_tokens)

            return result

        except Exception as exc:
            message = str(exc).lower()
            is_rate_limit = (
                "429" in message
                or "rate_limit" in message
                or "rate limit" in message
            )
            is_connection_error = (
                "apiconnectionerror" in message
                or "connection error" in message
                or "connection reset" in message
            )

            if attempt >= max_retries or not (is_rate_limit or is_connection_error):
                raise

            wait_seconds = 65 if is_rate_limit else 5 * (attempt + 1)
            print(f"Groq call failed ({type(exc).__name__}). Retrying in {wait_seconds}s...")
            time.sleep(wait_seconds)

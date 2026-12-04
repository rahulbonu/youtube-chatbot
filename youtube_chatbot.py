"""Compatibility shim.

The engine now lives in the ytchat package, one module per concern. This
file re-exports its public API so existing imports keep working:

    from youtube_chatbot import ask_question      # still fine
    from ytchat.chat import ask_question          # where it actually lives

See ytchat/__init__.py for the module map. New code should import from
ytchat directly.
"""

from ytchat import *                      # noqa: F401,F403
from ytchat import __all__                # noqa: F401

# Names used by eval/ and the tests that are not part of the public API.
from ytchat.config import (                # noqa: F401
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    EXPAND_TOP_N,
    LEXICAL_WEIGHT,
    MAX_CONTEXT_CHUNKS,
    MIN_SEMANTIC_SCORE,
    NEIGHBOUR_RADIUS,
    SCORE_FLOOR,
    SEMANTIC_WEIGHT,
    TOP_K,
)
from ytchat.budget import (                # noqa: F401
    GROQ_BUDGET,
    _estimate_tokens,
)
from ytchat.chat import (                  # noqa: F401
    FOLLOWUP_MAX_CHARS,
    OVERVIEW_CHUNKS,
    OVERVIEW_CHUNKS_WITH_SUMMARY,
)
from ytchat.index import (
    score_chunks,                 # noqa: F401
    embed_texts,
    _lexical_scores,
)
from ytchat.keyvalid import _short_error   # noqa: F401
from ytchat.storage import VIDEO_CACHE     # noqa: F401

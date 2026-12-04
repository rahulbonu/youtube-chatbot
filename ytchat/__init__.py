"""YouTube RAG chatbot.

How the video's text is obtained, in this order:

  1. YouTube's own captions (fast and free, but blocked on cloud servers).
  2. Supadata, which fetches those same captions from servers YouTube does
     not block.
  3. Gemini watching the video itself, for videos with no captions at all.

The text is then split into timestamped chunks, embedded with the Gemini
embedding API (no local model, so it fits in a small server), and the best
chunks are sent to Groq together with recent chat history.

Modules
-------
config      settings, read once from the environment
keys        per-request API keys and the clients built from them
budget      pacing Groq calls inside the free tier's token budget
helpers     link parsing, time formatting, video metadata
captions    transcripts that already exist (YouTube, then Supadata)
transcribe  Gemini watching the video, when no captions exist
index       chunking, embeddings, hybrid search
storage     the processed-video cache, in memory and on disk
loader      turning a link into a searchable video, in the background
chat        answering questions, including whole-video questions
summary     the timestamped summary, cached per language
keyvalid    checking a visitor's keys for the API Keys tab
"""

from .config import (
    ALLOW_SERVER_KEYS,
    EMBED_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    MAX_VIDEO_SECONDS,
    SEGMENT_SECONDS,
    SUPADATA_API_KEY,
    SUPPORTED_LANGUAGES,
    YOUTUBE_API_KEY,
)
from .keys import Keys, get_gemini_client, get_llm, resolve_keys
from .helpers import (
    extract_video_id,
    format_iso_duration,
    format_timestamp,
    get_video_info,
    iso_to_seconds,
    validate_language,
)
from .transcribe import list_gemini_models, plan_segments
from .index import (
    DEFAULT_PARAMS,
    RetrievalParams,
    combine_scores,
    search_chunks,
    select_indices,
    split_into_chunks,
)
from .storage import build_index
from .loader import (
    get_job_status,
    load_video,
    needs_processing,
    start_load_job,
)
from .chat import (
    ask_question,
    build_search_query,
    is_global_question,
    overview_indices,
)
from .summary import generate_summary
from .keyvalid import validate_keys

__all__ = [
    "ALLOW_SERVER_KEYS", "EMBED_MODEL", "GEMINI_API_KEY", "GEMINI_MODEL",
    "GROQ_API_KEY", "GROQ_MODEL", "MAX_VIDEO_SECONDS", "SEGMENT_SECONDS",
    "SUPADATA_API_KEY", "SUPPORTED_LANGUAGES", "YOUTUBE_API_KEY",
    "Keys", "get_gemini_client", "get_llm", "resolve_keys",
    "extract_video_id", "format_iso_duration", "format_timestamp",
    "get_video_info", "iso_to_seconds", "validate_language",
    "plan_segments",
    "DEFAULT_PARAMS", "RetrievalParams", "combine_scores", "search_chunks",
    "select_indices", "split_into_chunks",
    "build_index", "needs_processing",
    "get_job_status", "load_video", "start_load_job",
    "ask_question", "build_search_query", "is_global_question",
    "overview_indices",
    "generate_summary",
    "list_gemini_models", "validate_keys",
]

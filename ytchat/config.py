"""Settings, read once from the environment.

Every other module imports from here, so each setting has exactly one
definition and one default.
"""

import os
import re
import json
import time
import gc
import threading
from collections import OrderedDict, deque
from urllib.parse import urlparse, parse_qs, urlencode
from urllib.request import urlopen, Request
from urllib.error import HTTPError

import numpy as np
from googleapiclient.discovery import build
from youtube_transcript_api import YouTubeTranscriptApi

from google import genai
from google.genai import types

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from dotenv import load_dotenv

load_dotenv()


# =========================================================
# CONFIGURATION
# =========================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")  # optional (title/channel/duration)
# Optional: transcript service that works from cloud servers (supadata.ai).
SUPADATA_API_KEY = os.getenv("SUPADATA_API_KEY")

# Model names are configurable because Google renames/retires models.
# If you get a "model not found" error, set GEMINI_MODEL / EMBED_MODEL
# in Render's Environment variables to a current model name.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
# Optional second model, used only if the main one keeps failing.
# Leave unset unless you know a valid model name (see /api/gemini-models).
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "")

# Long videos are read in clips so the free per-minute token limit is not hit.
SEGMENT_SECONDS = int(os.getenv("GEMINI_SEGMENT_SECONDS", "1200"))  # 20 min
MAX_VIDEO_SECONDS = int(os.getenv("MAX_VIDEO_SECONDS", "7200"))     # 2 hours

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# "Bring your own key": visitors can send their own keys from the browser.
# When ALLOW_SERVER_KEYS is true, a visitor who sends no keys falls back to the
# keys in .env (convenient locally). Set ALLOW_SERVER_KEYS=false on a public
# deployment so every visitor must supply their own keys and the owner's free
# quota is never spent by strangers.
ALLOW_SERVER_KEYS = os.getenv("ALLOW_SERVER_KEYS", "true").strip().lower() not in (
    "false", "0", "no", "off"
)

if not GROQ_API_KEY:
    print("NOTE: GROQ_API_KEY not set - visitors must supply their own Groq key.")

if not GEMINI_API_KEY:
    print("NOTE: GEMINI_API_KEY not set - visitors must supply their own Gemini key.")

if not ALLOW_SERVER_KEYS:
    print("ALLOW_SERVER_KEYS=false - every visitor must bring their own keys.")


# ---- shared by several modules, defined once here ----

SUPPORTED_LANGUAGES = ["English", "Hindi", "Hinglish"]

# YouTube often exposes ~20 auto-translated caption tracks. They come back in
# alphabetical order, so transcript_list[0] is "Arabic", not the original
# language: without an explicit preference an English video gets indexed from
# an Arabic translation. Tracks carry no "is original" flag, so the order
# below is the fallback once the caller's own preference is exhausted.
CAPTION_LANGUAGE_ORDER = ["en", "hi"]

# The answer language the visitor picked is a good hint for which captions to
# read, since it is usually the language they expect the video to be in.
LANGUAGE_CAPTION_CODE = {"English": "en", "Hindi": "hi", "Hinglish": "hi"}

# The project root, which is the parent of this package. Two dirnames, not
# one: this file moved into ytchat/ when the engine was split up, and the
# cache must stay at the project root or every already-processed video is
# orphaned and silently re-indexed.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "video_data")
os.makedirs(DATA_DIR, exist_ok=True)

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
# Tuned with eval/. At k=4 a question needing two separate passages got
# both only 30% of the time; at k=8 it is 80%, for ~1.8 extra chunks on
# ordinary questions and almost no extra noise on off-topic ones.
TOP_K = 8

# --- retrieval tuning -------------------------------------------------
# Hybrid search: meaning-based and word-based scores are blended, because
# embeddings are weak on exact tokens (names, acronyms, numbers) while
# keyword matching is weak on paraphrases.
SEMANTIC_WEIGHT = 0.7
LEXICAL_WEIGHT = 0.3

# Keep a chunk only if it scores at least this fraction of the best chunk.
# Stops a question the video never answers from returning TOP_K irrelevant
# chunks, which is what makes an LLM invent a confident answer.
SCORE_FLOOR = 0.6

# Raw cosine below this means "not really about this" even if it is the best
# match available. Measured with eval/sweep.py: at 0.25 an off-topic question
# still pulled ~6 chunks of unrelated context; at 0.65 it pulls ~2, with no
# loss of hit rate on the question set.
MIN_SEMANTIC_SCORE = 0.65

# A 900-character chunk often splits an explanation down the middle, so the
# neighbours of the strongest hits are included too.
# Expanding only the single best hit keeps 82% continuation coverage
# (eval measures "is the chunk after the answer also sent?") for one extra
# chunk. Expanding the top 3 reached 100% but doubled the context; dropping
# expansion entirely fell to 46%.
NEIGHBOUR_RADIUS = 1
EXPAND_TOP_N = 1
MAX_CONTEXT_CHUNKS = 10

# Reranking: a second pass over the strongest candidates only.
# The first pass is recall-oriented and reliably puts the right chunk in the
# top few; this pass tries to put it first. See index.rerank_scores.
RERANK = os.getenv("RERANK", "true").strip().lower() not in ("false", "0", "no", "off")
# Depth 5 measured better than 8 or 12: reconsidering more candidates gave
# the reranker room to promote a wrong one, and at depth 8+ with weight 0.5
# the hit rate fell from 100% to 98%.
RERANK_DEPTH = int(os.getenv("RERANK_DEPTH", "5"))
RERANK_WEIGHT = float(os.getenv("RERANK_WEIGHT", "0.5"))  # 0 = ignore, 1 = replace

# Off by default. The adjacent-word bonus is a reasonable idea that measured
# flat on this dataset - identical scores at 0.0 and 0.5, and slightly worse
# at depth 5 - so it stays available but unused rather than being credited
# with a gain it did not produce.
PHRASE_WEIGHT = float(os.getenv("PHRASE_WEIGHT", "0.0"))

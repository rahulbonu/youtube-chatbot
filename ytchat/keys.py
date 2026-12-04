"""Per-request API keys and the clients built from them.

Clients are cached per key rather than built once at import, because each
visitor brings their own keys.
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

from .config import *


# =========================================================
# PER-REQUEST API KEYS
# =========================================================
# Clients are built per key instead of once at import, because the keys can
# differ on every request. Key values are never logged, cached to disk or put
# into job/error payloads.

class Keys:
    """The API keys used to serve one request."""

    __slots__ = ("groq", "gemini")

    def __init__(self, groq=None, gemini=None):
        self.groq = (groq or "").strip() or None
        self.gemini = (gemini or "").strip() or None

    def __repr__(self):
        # Deliberately hides the key material so stack traces stay safe.
        return (f"Keys(groq={'set' if self.groq else 'none'}, "
                f"gemini={'set' if self.gemini else 'none'})")


def resolve_keys(groq=None, gemini=None) -> Keys:
    """Visitor keys win; .env is used only as a fallback, and only if allowed."""
    keys = Keys(groq, gemini)

    if ALLOW_SERVER_KEYS:
        keys.groq = keys.groq or (GROQ_API_KEY or None)
        keys.gemini = keys.gemini or (GEMINI_API_KEY or None)

    return keys


MAX_CACHED_CLIENTS = 8
_CLIENT_CACHE = OrderedDict()
_LLM_CACHE = OrderedDict()
_CLIENT_LOCK = threading.Lock()


def _cached(cache, cache_key, build):
    with _CLIENT_LOCK:
        if cache_key in cache:
            cache.move_to_end(cache_key)
            return cache[cache_key]

    value = build()

    with _CLIENT_LOCK:
        cache[cache_key] = value
        cache.move_to_end(cache_key)
        while len(cache) > MAX_CACHED_CLIENTS:
            cache.popitem(last=False)

    return value


def get_gemini_client(api_key):
    """Gemini client for this key, or None when there is no key."""
    if not api_key:
        return None

    def build():
        try:
            # Reading a long video can take several minutes (timeout is in ms).
            return genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=600_000),
            )
        except Exception:
            return genai.Client(api_key=api_key)

    return _cached(_CLIENT_CACHE, api_key, build)


def get_llm(api_key, max_tokens=3000):
    """Groq chat model for this key."""
    if not api_key:
        raise ValueError(
            "Groq API key missing. Open the API Keys tab and add your own key."
        )

    def build():
        return ChatGroq(
            model=GROQ_MODEL,
            temperature=0,
            max_tokens=max_tokens,
            api_key=api_key,
        )

    return _cached(_LLM_CACHE, (api_key, max_tokens), build)

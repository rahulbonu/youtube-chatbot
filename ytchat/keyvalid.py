"""Checking a visitor's keys for the API Keys tab.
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
from .keys import get_gemini_client, get_llm


# =========================================================
# KEY VALIDATION (for the "API Keys" tab)
# =========================================================

def _short_error(exc) -> str:
    """A short, safe message for the UI. Never echoes the key itself."""
    text = str(exc).strip() or exc.__class__.__name__
    lowered = text.lower()

    if "401" in text or "unauthor" in lowered or "api_key_invalid" in lowered \
            or "invalid api key" in lowered or "api key not valid" in lowered:
        return "That key is not valid."

    if "403" in text or "permission" in lowered:
        return "That key does not have permission for this service."

    if "429" in text or "quota" in lowered or "rate" in lowered:
        return "The key is valid, but its quota or rate limit is currently used up."

    return text[:200]


def validate_keys(groq_key=None, gemini_key=None) -> dict:
    """Check each supplied key with one cheap live call.

    Returns a per-key result. Keys that were not supplied are reported as
    "skipped" rather than failed.
    """
    result = {}

    if groq_key:
        try:
            # A reply that comes back at all means the key authenticated.
            # The text itself can be empty: this model "thinks" first and a
            # small token budget leaves nothing for visible output.
            get_llm(groq_key, max_tokens=64).invoke("Reply with: ok")
            result["groq"] = {"valid": True, "error": None}
        except Exception as exc:
            result["groq"] = {"valid": False, "error": _short_error(exc)}
    else:
        result["groq"] = {"valid": False, "error": None, "skipped": True}

    if gemini_key:
        try:
            client = get_gemini_client(gemini_key)
            next(iter(client.models.list()), None)  # cheapest authenticated call
            result["gemini"] = {"valid": True, "error": None}
        except Exception as exc:
            result["gemini"] = {"valid": False, "error": _short_error(exc)}
    else:
        result["gemini"] = {"valid": False, "error": None, "skipped": True}

    return result

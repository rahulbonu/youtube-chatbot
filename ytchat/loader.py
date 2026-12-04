"""Turning a link into a searchable video, in the background.

Loading can take minutes, so it runs on a thread and the client polls for
progress rather than holding a request open.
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


# Background loading jobs: video_id -> {"state", "stage", "error"}
JOBS = {}
_JOBS_LOCK = threading.Lock()
from .keys import resolve_keys
from .helpers import extract_video_id, validate_language, get_video_info
from .captions import fetch_captions, fetch_supadata_transcript
from .transcribe import gemini_video_to_text
from .index import split_into_chunks, embed_texts, search_chunks
from .storage import *


# Background loading jobs: video_id -> {"state", "stage", "error"}
JOBS = {}
_JOBS_LOCK = threading.Lock()


def _stage(video_id: str, message: str):
    job = JOBS.get(video_id)
    if job and job.get("state") == "processing":
        job["stage"] = message
    print(f"[{video_id}] {message}")


# =========================================================
# LOAD VIDEO (only the link is needed)
# =========================================================

def load_video(video_url: str, keys=None, answer_language=None) -> dict:
    keys = keys or resolve_keys()
    video_id = extract_video_id(video_url)

    if video_id in VIDEO_CACHE:
        VIDEO_CACHE.move_to_end(video_id)
        return VIDEO_CACHE[video_id]

    saved = _load_from_disk(video_id)
    if saved:
        print("Loaded video from disk.")
        _remember(video_id, saved)
        return saved

    _stage(video_id, "Checking the video details and captions...")
    info = get_video_info(video_id)

    text = None
    source = None
    language = "Unknown"

    # Try 1: YouTube captions (usually blocked on cloud servers).
    try:
        captions = fetch_captions(
            video_id,
            info.get("default_audio_language"),
            answer_language=answer_language,
        )
        if len(captions["text"]) >= 200:
            text = captions["text"]
            language = captions["language"]
            source = "captions"
    except Exception as exc:
        print(f"Captions unavailable: {exc}")

    # Try 2: Supadata (existing captions via their servers, works on Render).
    if text is None and SUPADATA_API_KEY:
        try:
            _stage(video_id, "Fetching the transcript from Supadata...")
            result = fetch_supadata_transcript(video_id, info.get("default_audio_language"))
            if len(result["text"]) >= 200:
                text = result["text"]
                language = result["language"]
                source = "supadata"
        except Exception as exc:
            print(f"Supadata unavailable: {exc}")

    # Try 3: Gemini reads the video directly from the YouTube link.
    if text is None:
        _stage(video_id, "Gemini is watching the video. A long video can take a few minutes...")
        text = gemini_video_to_text(
            video_id, info.get("duration_seconds"), keys=keys
        )
        source = "gemini"

    return build_index(video_id, info, text, source, language, keys=keys)


def ensure_loaded(video_id: str, video_url=None, keys=None) -> dict:
    """Return loaded video data; transparently reload after a server restart."""
    if video_id in VIDEO_CACHE:
        VIDEO_CACHE.move_to_end(video_id)
        return VIDEO_CACHE[video_id]

    saved = _load_from_disk(video_id)
    if saved:
        _remember(video_id, saved)
        return saved

    if video_url and extract_video_id(video_url) == video_id:
        return load_video(video_url, keys=keys)

    raise ValueError("Video is not loaded. Please load it again.")


# =========================================================
# BACKGROUND LOADING (so no single request can time out)
# =========================================================

def _run_job(video_id: str, video_url: str, keys=None, answer_language=None):
    try:
        load_video(video_url, keys=keys, answer_language=answer_language)
        JOBS[video_id].update({"state": "done", "stage": "Done", "error": None})
    except ValueError as exc:
        JOBS[video_id].update({"state": "error", "error": str(exc)})
    except Exception as exc:
        print("Load job failed:", repr(exc))
        JOBS[video_id].update({"state": "error", "error": f"Video loading failed: {exc}"})


def needs_processing(video_id: str) -> bool:
    """True only if loading this video will really spend API quota
    (not cached, not saved on disk, not already being processed)."""
    if video_id in VIDEO_CACHE:
        return False

    job = JOBS.get(video_id)
    if job and job["state"] == "processing":
        return False

    return _load_from_disk(video_id) is None


def start_load_job(video_url: str, keys=None, answer_language=None) -> dict:
    """Start loading a video in the background (instant if already loaded)."""
    keys = keys or resolve_keys()
    video_id = extract_video_id(video_url)  # raises ValueError for bad links

    if video_id in VIDEO_CACHE or _load_from_disk(video_id) is not None:
        load_video(video_url, keys=keys, answer_language=answer_language)
        return {"video_id": video_id}

    with _JOBS_LOCK:
        job = JOBS.get(video_id)

        if job is None or job["state"] in ("error", "done"):
            JOBS[video_id] = {
                "state": "processing",
                "stage": "Starting...",
                "error": None,
            }
            threading.Thread(
                target=_run_job,
                args=(video_id, video_url, keys, answer_language),
                daemon=True,
            ).start()

    return {"video_id": video_id}


def get_job_status(video_id: str) -> dict:
    data = VIDEO_CACHE.get(video_id)

    if data is None:
        data = _load_from_disk(video_id)
        if data is not None:
            _remember(video_id, data)

    if data is not None:
        return {"state": "done", "stage": "Done", "error": None, "data": data}

    job = JOBS.get(video_id)
    if job:
        return {"state": job["state"], "stage": job["stage"], "error": job["error"]}

    return {"state": "unknown", "stage": None, "error": None}

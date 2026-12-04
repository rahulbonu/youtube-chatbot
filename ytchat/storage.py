"""Where processed videos live: an in-memory cache backed by disk.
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
from .jobs import _stage
from .keys import resolve_keys
from .index import embed_texts, split_into_chunks


VIDEO_CACHE = OrderedDict()
MAX_CACHED_VIDEOS = 3


VIDEO_CACHE = OrderedDict()
MAX_CACHED_VIDEOS = 3


# =========================================================
# STORAGE (memory cache + disk)
# =========================================================

def _remember(video_id: str, data: dict):
    VIDEO_CACHE[video_id] = data
    VIDEO_CACHE.move_to_end(video_id)

    while len(VIDEO_CACHE) > MAX_CACHED_VIDEOS:
        VIDEO_CACHE.popitem(last=False)
        gc.collect()


def _paths(video_id: str):
    return (
        os.path.join(DATA_DIR, f"{video_id}.json"),
        os.path.join(DATA_DIR, f"{video_id}.npy"),
    )


def _save_to_disk(video_id: str, data: dict):
    json_path, npy_path = _paths(video_id)
    try:
        with open(json_path, "w", encoding="utf-8") as file:
            json.dump({
                "version": 2,
                "video": data["video"],
                "source": data["source"],
                "language": data["language"],
                "notes": data["notes"],
                "chunks": data["chunks"],
                # Summaries are expensive (several Groq calls) and were being
                # thrown away after every request. Cached per language.
                "summaries": data.get("summaries", {}),
            }, file, ensure_ascii=False)

        if data.get("embeddings") is not None:
            np.save(npy_path, data["embeddings"])
        elif os.path.isfile(npy_path):
            os.remove(npy_path)
    except Exception as exc:
        print("Could not save video data to disk:", repr(exc))


def _load_from_disk(video_id: str):
    json_path, npy_path = _paths(video_id)

    if not os.path.isfile(json_path):
        return None

    try:
        with open(json_path, "r", encoding="utf-8") as file:
            saved = json.load(file)

        if saved.get("version") != 2:
            return None

        embeddings = np.load(npy_path) if os.path.isfile(npy_path) else None

        if embeddings is not None and len(embeddings) != len(saved["chunks"]):
            embeddings = None

        saved["embeddings"] = embeddings
        saved.setdefault("summaries", {})
        return saved
    except Exception as exc:
        print("Could not read saved video data:", repr(exc))
        return None


def build_index(video_id: str, info: dict, text: str, source: str,
                language: str, keys=None) -> dict:
    _stage(video_id, "Building the searchable index for this video...")
    chunks = split_into_chunks(text)

    if not chunks:
        raise ValueError("No text could be extracted from this video.")

    embeddings = None

    keys = keys or resolve_keys()

    if keys.gemini:
        try:
            embeddings = embed_texts(chunks, "RETRIEVAL_DOCUMENT", keys=keys)
        except Exception as exc:
            print("Embedding failed, keyword search will be used:", repr(exc))

    data = {
        "video": info,
        "source": source,
        "language": language,
        "notes": text,
        "chunks": chunks,
        "embeddings": embeddings,
        "summaries": {},
    }

    _save_to_disk(video_id, data)
    _remember(video_id, data)

    print(f"Indexed {len(chunks)} chunks (source: {source}, embeddings: {embeddings is not None}).")

    return data

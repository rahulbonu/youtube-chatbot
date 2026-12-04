"""Getting a transcript that already exists.

YouTube's own captions first; Supadata second, because YouTube blocks
caption requests from cloud servers.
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
from .helpers import format_timestamp


# =========================================================
# STEP 1: YOUTUBE CAPTIONS (may be blocked on cloud servers)
# =========================================================

def _pick_caption_track(transcript_list, wanted_codes):
    """Choose a caption track, preferring the wanted languages in order.

    Within one language a manually written track beats an auto-generated
    one, because auto-generated tracks for a non-original language are
    machine translations of machine transcription.
    """
    for code in wanted_codes:
        matching = [
            item for item in transcript_list
            if item.language_code.lower().split("-")[0] == code
        ]
        if matching:
            manual = [item for item in matching if not item.is_generated]
            return manual[0] if manual else matching[0]

    # Nothing preferred is available: a human-written track in any language
    # still beats a machine translation.
    manual = [item for item in transcript_list if not item.is_generated]
    return manual[0] if manual else transcript_list[0]


def fetch_captions(video_id: str, preferred_language=None,
                   answer_language=None) -> dict:
    api = YouTubeTranscriptApi()
    transcript_list = list(api.list(video_id))

    if not transcript_list:
        raise ValueError("No captions available for this video.")

    wanted = []

    # 1. the video's own audio language, when YOUTUBE_API_KEY told us
    if preferred_language:
        wanted.append(preferred_language.lower().split("-")[0])

    # 2. the language the visitor asked answers in
    if answer_language in LANGUAGE_CAPTION_CODE:
        wanted.append(LANGUAGE_CAPTION_CODE[answer_language])

    # 3. the standing fallback order
    wanted.extend(CAPTION_LANGUAGE_ORDER)

    seen = set()
    wanted = [c for c in wanted if not (c in seen or seen.add(c))]

    selected = _pick_caption_track(transcript_list, wanted)

    fetched = selected.fetch()

    lines = []
    block_start = None
    block_text = []

    for item in fetched:
        piece = (item.text or "").strip().replace("\n", " ")
        if not piece:
            continue

        start = float(item.start)

        if block_start is None:
            block_start = start
        elif start - block_start >= 25:
            lines.append(f"[{format_timestamp(block_start)}] {' '.join(block_text)}")
            block_start = start
            block_text = []

        block_text.append(piece)

    if block_text:
        lines.append(f"[{format_timestamp(block_start)}] {' '.join(block_text)}")

    text = "\n".join(lines)

    if not text.strip():
        raise ValueError("Transcript is empty.")

    return {"text": text, "language": selected.language}


# =========================================================
# STEP 1b: SUPADATA (existing captions, fetched from their servers)
# =========================================================

def _supadata_request(path: str):
    request = Request(
        "https://api.supadata.ai" + path,
        headers={
            "x-api-key": SUPADATA_API_KEY,
            "Accept": "application/json",
            "User-Agent": "youtube-chatbot/1.0",
        },
    )
    with urlopen(request, timeout=60) as response:
        body = response.read().decode("utf-8") or "{}"
        return response.status, json.loads(body)


def _supadata_poll(job_id: str, timeout=150) -> dict:
    deadline = time.time() + timeout

    while time.time() < deadline:
        _, data = _supadata_request(f"/v1/transcript/{job_id}")
        state = data.get("status")

        if state == "completed":
            return data
        if state == "failed":
            raise ValueError(f"Supadata job failed: {data.get('error')}")

        time.sleep(2)

    raise ValueError("Supadata job time out.")


def _pairs_to_marked_text(pairs: list, block_seconds=25) -> str:
    """pairs = [(start_seconds, text)] -> one '[MM:SS] text' line per ~25s."""
    lines = []
    block_start = None
    block_text = []

    for start, piece in pairs:
        piece = (piece or "").strip().replace("\n", " ")
        if not piece:
            continue

        if block_start is None:
            block_start = start
        elif start - block_start >= block_seconds:
            lines.append(f"[{format_timestamp(block_start)}] {' '.join(block_text)}")
            block_start = start
            block_text = []

        block_text.append(piece)

    if block_text:
        lines.append(f"[{format_timestamp(block_start)}] {' '.join(block_text)}")

    return "\n".join(lines)


def fetch_supadata_transcript(video_id: str, preferred_language=None) -> dict:
    if not SUPADATA_API_KEY:
        raise ValueError("SUPADATA_API_KEY is not set.")

    # mode=native: only existing captions (1 credit), never paid AI generation.
    query = {
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "mode": "native",
    }
    if preferred_language:
        query["lang"] = preferred_language.lower().split("-")[0]

    try:
        status, data = _supadata_request("/v1/transcript?" + urlencode(query))

        if status == 202 and data.get("jobId"):
            data = _supadata_poll(data["jobId"])

    except HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8")[:200]
        except Exception:
            pass
        raise ValueError(f"Supadata error {exc.code}: {detail}")

    content = data.get("content")

    if isinstance(content, list) and content:
        pairs = [
            (float(item.get("offset", 0)) / 1000.0, item.get("text", ""))
            for item in content
            if isinstance(item, dict)
        ]
        text = _pairs_to_marked_text(pairs)
    elif isinstance(content, str) and content.strip():
        text = content.strip()
    else:
        raise ValueError("Supadata could not find a transcript for this video.")

    return {"text": text, "language": data.get("lang") or "Unknown"}

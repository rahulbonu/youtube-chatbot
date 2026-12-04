"""Gemini watching the video itself.

The fallback for videos with no captions available. Slow and quota-heavy,
so it runs only when the two caption paths have failed.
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
from .keys import Keys, resolve_keys, get_gemini_client
from .helpers import format_timestamp


# =========================================================
# STEP 2: GEMINI WATCHES THE YOUTUBE LINK (no captions needed)
# =========================================================

VIDEO_NOTES_PROMPT = """
You are preparing complete study material from this YouTube video so that a
chatbot can later clear a student's doubts about it.

Watch and listen to the ENTIRE video, then write detailed, faithful notes.

RULES:
- Cover EVERY topic, definition, explanation, example, analogy, step, formula,
  code snippet, number, comparison and conclusion, in the order presented.
- Also include important text shown on screen or on slides.
- Write full explanatory sentences (not just keywords), so each part makes
  sense on its own.
- Keep the video's own language (Hindi in Devanagari, Hinglish in Roman
  script, or English). Keep technical terms as they are.
- Organize with '## [MM:SS] Topic name' headings.
- TIMESTAMPS ARE REQUIRED: start every heading and every paragraph with the
  real video playback time where that part is discussed, in the exact form
  [MM:SS] (use [H:MM:SS] after the first hour), for example [05:32]. Put each
  paragraph on its own line. Use only times that really occur in the video.
- Do not add outside information. Do not invent anything.
- Skip greetings, sponsor messages and filler.
"""


SEGMENT_NOTE = """

IMPORTANT: this is only ONE PART of a longer video (part {index} of {total}).
- Write notes only for what is in THIS part.
- In this clip the time starts at 00:00, so write every [MM:SS] marker
  relative to the start of THIS clip.
- Do not write an overall introduction or conclusion for the whole video.
"""

_GEMINI_MARKER = re.compile(r"\[(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\]")


def _marker_seconds(match) -> int:
    return (
        int(match.group(1) or 0) * 3600
        + int(match.group(2)) * 60
        + int(match.group(3))
    )


def _shift_markers(text: str, offset: int, clip_length: int) -> str:
    """Turn clip-relative [MM:SS] markers into real video time."""
    if offset <= 0:
        return text

    times = [_marker_seconds(m) for m in _GEMINI_MARKER.finditer(text)]

    # If Gemini already wrote absolute video time, do not shift twice.
    if not times or max(times) > clip_length + 90:
        return text

    return _GEMINI_MARKER.sub(
        lambda m: f"[{format_timestamp(_marker_seconds(m) + offset)}]", text
    )


def _gemini_call(video_id: str, start=None, end=None, note="", keys=None) -> str:
    """One Gemini request for the whole video, or for a start..end clip (seconds)."""
    keys = keys or resolve_keys()
    client = get_gemini_client(keys.gemini)

    if client is None:
        raise ValueError(
            "Gemini API key missing. Open the API Keys tab and add your own key."
        )

    video_url = f"https://www.youtube.com/watch?v={video_id}"

    config_kwargs = {"temperature": 0.2}

    # Lower frame resolution = far fewer tokens for long videos.
    media_resolution = getattr(types, "MediaResolution", None)
    if media_resolution is not None and hasattr(media_resolution, "MEDIA_RESOLUTION_LOW"):
        config_kwargs["media_resolution"] = media_resolution.MEDIA_RESOLUTION_LOW

    part_kwargs = {"file_data": types.FileData(file_uri=video_url)}

    if start is not None and end is not None:
        part_kwargs["video_metadata"] = types.VideoMetadata(
            start_offset=f"{int(start)}s",
            end_offset=f"{int(end)}s",
        )

    contents = types.Content(parts=[
        types.Part(**part_kwargs),
        types.Part(text=VIDEO_NOTES_PROMPT + note),
    ])

    models = [GEMINI_MODEL]
    if GEMINI_FALLBACK_MODEL and GEMINI_FALLBACK_MODEL != GEMINI_MODEL:
        models.append(GEMINI_FALLBACK_MODEL)

    response = None
    last_exc = None
    primary_exc = None
    quota_waits = 0

    for model_name in models:
        attempt = 0

        while attempt < 3:
            attempt += 1

            try:
                label = "" if start is None else f" [{int(start)}s-{int(end)}s]"
                print(f"Asking Gemini ({model_name}){label} (try {attempt}/3)...")

                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                break

            except Exception as exc:
                last_exc = exc
                if model_name == models[0]:
                    primary_exc = exc

                message = str(exc).lower()
                print("Gemini video error:", repr(exc))

                is_quota = (
                    "429" in message
                    or "resource_exhausted" in message
                    or "quota" in message
                )
                overloaded = (
                    "503" in message
                    or "unavailable" in message
                    or "overloaded" in message
                    or "high demand" in message
                    or "500" in message
                    or "internal" in message
                    or "deadline" in message
                )

                # Free-tier limit is per minute: wait for the window to reset.
                if is_quota and quota_waits < 2:
                    quota_waits += 1
                    attempt -= 1
                    _stage(video_id, "Gemini's per-minute limit was reached. Waiting a minute, then retrying...")
                    time.sleep(65)
                    continue

                if overloaded and attempt < 3:
                    time.sleep(8 * attempt)
                    continue

                break

        if response is not None:
            break

    if response is None:
        final_exc = primary_exc or last_exc
        message = str(final_exc).lower()

        if "getaddrinfo" in message or "11001" in message or "connecterror" in message \
                or "connection" in message or "timed out" in message:
            raise ValueError(
                "Network problem: the request could not reach Gemini's servers. "
                "Check your internet connection, and any VPN or DNS settings."
            )
        if "503" in message or "unavailable" in message or "high demand" in message:
            raise ValueError(
                "Gemini is overloaded right now. This is temporary and on "
                "Google's side. Wait a minute or two, then press Load Video again."
            )
        if "429" in message or "quota" in message or "resource_exhausted" in message:
            raise ValueError(
                "This Gemini key has reached its free limit, either per minute "
                "or for the day. Wait a while and try again, or choose a shorter "
                "video. You can check your usage at aistudio.google.com/usage."
            )
        if "404" in message and "model" in message:
            raise ValueError(
                "That Gemini model name is wrong or out of date. Set the "
                "GEMINI_MODEL environment variable to a current model name."
            )
        if (
            "private" in message
            or "permission" in message
            or "not found" in message
            or "invalid_argument" in message
            or "400" in message
        ):
            raise ValueError(
                "Gemini could not process this video. It must be public, so "
                "not private, unlisted or age-restricted."
            )
        raise ValueError(f"Gemini video processing failed: {final_exc}")

    return (getattr(response, "text", None) or "").strip()


def plan_segments(duration_seconds: int) -> list:
    """Split a long video into ~SEGMENT_SECONDS clips (last clip never tiny)."""
    segments = []
    start = 0

    while start < duration_seconds:
        end = min(start + SEGMENT_SECONDS, duration_seconds)
        if duration_seconds - end < 180:
            end = duration_seconds
        segments.append((start, end))
        start = end

    return segments


def gemini_video_to_text(video_id: str, duration_seconds=None, keys=None) -> str:
    keys = keys or resolve_keys()

    if not keys.gemini:
        raise ValueError(
            "This video has no captions, and no Gemini key was supplied to "
            "read it instead. Add your Gemini key on the API Keys tab."
        )

    if duration_seconds and duration_seconds > MAX_VIDEO_SECONDS:
        raise ValueError(
            f"This video is too long. The limit is "
            f"{MAX_VIDEO_SECONDS // 3600} hours."
        )

    # Short video (or unknown length): one request.
    if not duration_seconds or duration_seconds <= SEGMENT_SECONDS + 300:
        text = _gemini_call(video_id, keys=keys)

        if len(text) < 200:
            raise ValueError("Gemini could not read enough content from this video.")

        return text

    # Long video: process in parts so the per-minute token limit is not hit.
    segments = plan_segments(int(duration_seconds))
    parts = []

    for index, (start, end) in enumerate(segments, start=1):
        _stage(
            video_id,
            f"Gemini is watching the video: part {index} of {len(segments)} "
            f"({format_timestamp(start)} - {format_timestamp(end)})...",
        )

        note = SEGMENT_NOTE.format(index=index, total=len(segments))
        text = _gemini_call(video_id, start, end, note, keys=keys)
        text = _shift_markers(text, start, end - start)

        if len(text) >= 50:
            parts.append(text)

        if index < len(segments):
            time.sleep(30)  # let the per-minute token window recover

    combined = "\n\n".join(parts)

    if len(combined) < 200:
        raise ValueError("Gemini could not read enough content from this video.")

    return combined


def list_gemini_models(keys=None) -> list:
    """Model names this API key can use for generateContent."""
    keys = keys or resolve_keys()
    client = get_gemini_client(keys.gemini)

    if client is None:
        raise ValueError("No Gemini API key was supplied.")

    names = []
    for model in client.models.list():
        actions = getattr(model, "supported_actions", None) or []
        if not actions or "generateContent" in actions:
            names.append((getattr(model, "name", "") or "").replace("models/", ""))

    return sorted(set(n for n in names if n))

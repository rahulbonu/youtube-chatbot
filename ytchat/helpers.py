"""Small pure helpers: link parsing, time formatting, video metadata.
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
# HELPERS
# =========================================================

def extract_video_id(url: str) -> str:
    parsed = urlparse(str(url).strip())
    host = (parsed.hostname or "").lower()
    video_id = None

    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]

    elif host in ("youtube.com", "www.youtube.com", "m.youtube.com"):
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]

        elif parsed.path.startswith(("/shorts/", "/embed/", "/live/")):
            parts = parsed.path.strip("/").split("/")
            if len(parts) > 1:
                video_id = parts[1]

    if not video_id or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Invalid YouTube URL.")

    return video_id


def validate_language(language: str) -> str:
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError("Choose English, Hindi or Hinglish.")
    return language


def format_timestamp(seconds) -> str:
    seconds = max(0, int(float(seconds or 0)))
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_iso_duration(value: str) -> str:
    match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", value or "")
    if not match:
        return value or ""
    hours, minutes, seconds = (int(x or 0) for x in match.groups())
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


def iso_to_seconds(value: str):
    match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", value or "")
    if not match:
        return None
    hours, minutes, seconds = (int(x or 0) for x in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def _oembed_info(video_id: str):
    """Title/channel without any API key (works from cloud servers too)."""
    try:
        url = (
            "https://www.youtube.com/oembed?url="
            f"https://www.youtube.com/watch?v={video_id}&format=json"
        )
        request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(request, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
        return data.get("title"), data.get("author_name")
    except Exception as exc:
        # Missing titles are survivable, so this stays non-fatal - but say
        # why. Swallowing it silently once hid an SSL certificate failure
        # that looked like "the title just doesn't load sometimes" and took
        # far longer to find than it should have.
        print(f"oEmbed title lookup failed for {video_id}: {exc!r}")
        return None, None


def get_video_info(video_id: str) -> dict:
    thumbnail = f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg"

    info = {
        "video_id": video_id,
        "title": "YouTube Video",
        "channel": "Unknown",
        "description": "",
        "thumbnail": thumbnail,
        "duration": "",
        "duration_seconds": None,
        "default_audio_language": None,
    }

    if YOUTUBE_API_KEY:
        try:
            youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY, cache_discovery=False)
            response = youtube.videos().list(
                part="snippet,contentDetails", id=video_id
            ).execute()

            items = response.get("items", [])
            if items:
                snippet = items[0]["snippet"]
                info.update({
                    "title": snippet["title"],
                    "channel": snippet["channelTitle"],
                    "description": snippet.get("description", ""),
                    "thumbnail": snippet.get("thumbnails", {}).get("high", {}).get("url", thumbnail),
                    "duration": format_iso_duration(items[0]["contentDetails"]["duration"]),
                    "duration_seconds": iso_to_seconds(items[0]["contentDetails"]["duration"]),
                    "default_audio_language": (
                        snippet.get("defaultAudioLanguage") or snippet.get("defaultLanguage")
                    ),
                })
                return info
        except Exception as exc:
            print("YouTube Data API failed, using oEmbed:", repr(exc))

    title, channel = _oembed_info(video_id)
    if title:
        info["title"] = title
    if channel:
        info["channel"] = channel

    return info

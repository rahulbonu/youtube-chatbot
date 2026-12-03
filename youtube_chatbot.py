"""
YouTube RAG chatbot (no manual transcript needed).

How the video text is obtained (automatic, in this order):
  1. YouTube captions via youtube-transcript-api (fast, free).
  2. If captions are blocked on the server (common on Render), Supadata (if
     SUPADATA_API_KEY is set) fetches the existing captions for us.
  3. If that is not available either, the YouTube link
     is sent straight to the Gemini API, which watches/listens to the video on
     Google's servers and returns detailed notes of everything said and shown.

RAG: the text is split into chunks, embedded with the Gemini embedding API
(no local model, so it fits in Render's 512 MB RAM), and the best chunks are
sent to Groq's LLM together with recent chat history for follow-up doubts.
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
from dotenv import load_dotenv
from googleapiclient.discovery import build
from youtube_transcript_api import YouTubeTranscriptApi

from google import genai
from google.genai import types

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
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

VIDEO_CACHE = OrderedDict()
MAX_CACHED_VIDEOS = 3

# Background loading jobs: video_id -> {"state", "stage", "error"}
JOBS = {}
_JOBS_LOCK = threading.Lock()


def _stage(video_id: str, message: str):
    job = JOBS.get(video_id)
    if job and job.get("state") == "processing":
        job["stage"] = message
    print(f"[{video_id}] {message}")

# Groq chat models are created per request by get_llm(), because each visitor
# may bring a different key. Token budgets used below:
#   3000 - chat answers
#   2500 - summaries ("thinking" eats into this budget)
#   4500 - summary retry when the first attempt comes back empty
CHAT_TOKENS = 3000
SUMMARY_TOKENS = 2500
SUMMARY_TOKENS_BIG = 4500

# Notes written for one section during a map-reduce summary. These are bullet
# points, not prose, so they need far less room than the final summary.
SUMMARY_MAP_TOKENS = 1200

# How much transcript goes into one summary call. gpt-oss-20b has a 131k
# context window, so the old 4,000 was needlessly small: it turned a video
# that fits in one call into six, each re-sending the instructions and each
# generating its own notes. Most videos under ~20 minutes now take one call.
# 20,000 chars is about 5,000 input tokens; with the 2,500-token summary
# that is ~7,500, just inside an 8,000/min allowance. So a video up to
# roughly 20 minutes is summarised in ONE call, and only longer videos pay
# for map-reduce.
SUMMARY_PIECE_CHARS = int(os.getenv("SUMMARY_PIECE_CHARS", "20000"))

# Groq's free tier allows a fixed number of tokens per minute (8,000 at the
# time of writing; read it from the x-ratelimit-limit-tokens response header).
# Firing a map-reduce summary at that without pacing spends the whole minute
# in two calls and collects 429s for the rest - and starves any chat request
# that arrives meanwhile.
GROQ_TOKENS_PER_MINUTE = int(os.getenv("GROQ_TOKENS_PER_MINUTE", "8000"))


class _TokenBudget:
    """Keeps Groq calls inside a rolling per-minute token allowance.

    Calls wait for room instead of failing, and what they actually spent is
    recorded afterwards from Groq's own usage numbers, so the estimate only
    has to be roughly right.
    """

    def __init__(self, limit: int):
        self.limit = limit
        self._spent = deque()          # (timestamp, tokens)
        self._lock = threading.Lock()

    def _trim(self, now):
        while self._spent and now - self._spent[0][0] > 60:
            self._spent.popleft()

    def wait_for(self, tokens: int):
        if self.limit <= 0:
            return

        while True:
            with self._lock:
                now = time.time()
                self._trim(now)
                used = sum(t for _, t in self._spent)

                # Always let a call through when nothing is in flight, even
                # if it is bigger than the whole allowance: waiting forever
                # would be worse than letting Groq decide.
                if not self._spent or used + tokens <= self.limit:
                    return

                wait = 60 - (now - self._spent[0][0]) + 0.5

            print(f"Groq token budget reached; waiting {wait:.0f}s for room...")
            time.sleep(max(wait, 1.0))

    def record(self, tokens: int):
        if self.limit <= 0 or tokens <= 0:
            return

        with self._lock:
            now = time.time()
            self._trim(now)
            self._spent.append((now, tokens))


GROQ_BUDGET = _TokenBudget(GROQ_TOKENS_PER_MINUTE)


def _estimate_tokens(payload: dict, max_tokens: int) -> int:
    """Rough token cost of one call: ~4 characters per token, plus output."""
    chars = sum(len(str(v)) for v in payload.values())
    return chars // 4 + max_tokens


def _actual_tokens(result) -> int:
    """Tokens Groq says the call really cost, if it told us."""
    meta = getattr(result, "response_metadata", None) or {}
    usage = meta.get("token_usage") or {}
    return int(usage.get("total_tokens") or 0)


def invoke_summary_with_retry(chain, payload, max_retries=2, budget_tokens=0):
    """Run a Groq call, pacing it against the per-minute token allowance and
    retrying transient rate-limit/network errors."""
    for attempt in range(max_retries + 1):
        try:
            if budget_tokens:
                GROQ_BUDGET.wait_for(budget_tokens)

            result = chain.invoke(payload)

            if budget_tokens:
                GROQ_BUDGET.record(_actual_tokens(result) or budget_tokens)

            return result

        except Exception as exc:
            message = str(exc).lower()
            is_rate_limit = (
                "429" in message
                or "rate_limit" in message
                or "rate limit" in message
            )
            is_connection_error = (
                "apiconnectionerror" in message
                or "connection error" in message
                or "connection reset" in message
            )

            if attempt >= max_retries or not (is_rate_limit or is_connection_error):
                raise

            wait_seconds = 65 if is_rate_limit else 5 * (attempt + 1)
            print(f"Groq call failed ({type(exc).__name__}). Retrying in {wait_seconds}s...")
            time.sleep(wait_seconds)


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
    except Exception:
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


# =========================================================
# CHUNKING + EMBEDDINGS + SEARCH (no local ML model)
# =========================================================

_MARKER = re.compile(r"\[(?:\d{1,2}:)?\d{1,2}:\d{2}\]")
_STARTS_WITH_MARKER = re.compile(r"\s*(?:#+\s*)?\[(?:\d{1,2}:)?\d{1,2}:\d{2}\]")


def _last_marker(text: str):
    found = _MARKER.findall(text)
    return found[-1] if found else None


def split_into_chunks(text: str, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> list:
    """Split text into chunks. Every chunk begins with a [MM:SS] time marker
    (carried over from the previous chunk when needed) so answers can say
    when a topic was discussed."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    parts = re.split(r"(?<=[.!?।])\s+|\n+", text)

    units = []
    for part in parts:
        part = part.strip()
        while len(part) > size:
            cut = part.rfind(" ", 0, size)
            if cut < size // 2:
                cut = size
            units.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            units.append(part)

    chunks = []
    current = ""
    carried = None

    for unit in units:
        if current and len(current) + len(unit) + 1 > size:
            chunks.append(current)
            carried = _last_marker(current) or carried

            tail = current[-overlap:] if overlap else ""
            if " " in tail:
                tail = tail[tail.find(" ") + 1:]

            current = (tail + " " + unit).strip()

            if carried and not _STARTS_WITH_MARKER.match(current):
                current = f"{carried} {current}"
        else:
            current = (current + " " + unit).strip()

    if current:
        chunks.append(current)

    return chunks


def embed_texts(texts: list, task_type: str, keys=None, retries: int = 3) -> np.ndarray:
    keys = keys or resolve_keys()
    client = get_gemini_client(keys.gemini)

    if client is None:
        raise RuntimeError("Gemini client not configured.")

    vectors = []
    batch_size = 50

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        for attempt in range(retries):
            try:
                response = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                vectors.extend([item.values for item in response.embeddings])
                break
            except Exception as exc:
                message = str(exc).lower()
                is_rate_limit = "429" in message or "quota" in message or "resource_exhausted" in message
                if attempt >= retries - 1 or not is_rate_limit:
                    raise
                time.sleep(20 * (attempt + 1))

    array = np.array(vectors, dtype="float32")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return array / norms


def _tokenize(text: str) -> set:
    return {t for t in re.split(r"[\s,.;:!?()\[\]\"'।|/\\-]+", text.lower()) if len(t) > 1}


def _lexical_scores(query: str, chunks: list) -> np.ndarray:
    query_tokens = _tokenize(query)
    if not query_tokens:
        return np.zeros(len(chunks), dtype="float32")

    return np.array(
        [len(query_tokens & _tokenize(chunk)) / len(query_tokens) for chunk in chunks],
        dtype="float32",
    )


def _normalise(scores: np.ndarray) -> np.ndarray:
    """Scale scores to 0..1 so two different scoring methods can be mixed."""
    if scores.size == 0:
        return scores

    low = float(scores.min())
    high = float(scores.max())

    if high - low < 1e-9:
        return np.zeros_like(scores)

    return (scores - low) / (high - low)


class RetrievalParams:
    """The knobs retrieval is tuned with.

    Defaults come from the module constants, so the live app behaves exactly
    as before. The eval harness overrides them to sweep combinations without
    duplicating any of the scoring logic below.
    """

    __slots__ = ("semantic_weight", "lexical_weight", "score_floor",
                 "min_semantic", "neighbour_radius", "expand_top_n",
                 "max_chunks", "k")

    def __init__(self, semantic_weight=None, lexical_weight=None,
                 score_floor=None, min_semantic=None, neighbour_radius=None,
                 expand_top_n=None, max_chunks=None, k=None):
        self.semantic_weight = SEMANTIC_WEIGHT if semantic_weight is None else semantic_weight
        self.lexical_weight = LEXICAL_WEIGHT if lexical_weight is None else lexical_weight
        self.score_floor = SCORE_FLOOR if score_floor is None else score_floor
        self.min_semantic = MIN_SEMANTIC_SCORE if min_semantic is None else min_semantic
        self.neighbour_radius = NEIGHBOUR_RADIUS if neighbour_radius is None else neighbour_radius
        self.expand_top_n = EXPAND_TOP_N if expand_top_n is None else expand_top_n
        self.max_chunks = MAX_CONTEXT_CHUNKS if max_chunks is None else max_chunks
        self.k = TOP_K if k is None else k

    def __repr__(self):
        return (f"RetrievalParams(sem={self.semantic_weight}, "
                f"lex={self.lexical_weight}, floor={self.score_floor}, "
                f"min_sem={self.min_semantic}, radius={self.neighbour_radius}, "
                f"k={self.k})")


DEFAULT_PARAMS = RetrievalParams()


def combine_scores(semantic, lexical, params=None) -> np.ndarray:
    """Blend the meaning-based and word-based scores into one ranking."""
    params = params or DEFAULT_PARAMS

    if semantic is None:
        # No embeddings available: keyword matching is all we have.
        return lexical

    return (
        params.semantic_weight * _normalise(semantic)
        + params.lexical_weight * _normalise(lexical)
    )


def select_indices(scores, semantic, n_chunks, params=None) -> list:
    """Pick which chunks to send, given a ranking.

    Three rules, in order:
      1. A relevance floor - weak matches are dropped rather than padded out
         to k, so "the video does not cover this" stays answerable.
      2. An absolute floor - if even the best match is barely related, send
         one chunk only.
      3. Neighbour expansion - the chunks either side of the strongest hits
         are included, because explanations run across chunk boundaries.

    Returns chunk indices in video order.
    """
    params = params or DEFAULT_PARAMS

    if n_chunks == 0:
        return []

    ranked = [int(i) for i in np.argsort(-scores)[:params.k]]

    if not ranked:
        return []

    best = float(scores[ranked[0]])
    seeds = [i for i in ranked if float(scores[i]) >= best * params.score_floor]

    if semantic is not None and float(semantic[ranked[0]]) < params.min_semantic:
        seeds = ranked[:1]

    if not seeds:
        seeds = ranked[:1]

    selected = set(seeds)

    for index in seeds[:params.expand_top_n]:
        low = index - params.neighbour_radius
        high = index + params.neighbour_radius + 1
        for near in range(low, high):
            if 0 <= near < n_chunks:
                selected.add(near)

    # Keep the strongest chunks if expansion overshot the budget.
    if len(selected) > params.max_chunks:
        selected = set(
            sorted(selected, key=lambda i: -float(scores[i]))[:params.max_chunks]
        )

    # Video order, so the retrieved parts read in sequence.
    return sorted(selected)


def search_chunks(video_data: dict, query: str, k=TOP_K, keys=None,
                  params=None) -> list:
    """Find the parts of the video that answer this question."""
    chunks = video_data["chunks"]

    if not chunks:
        return []

    params = params or (DEFAULT_PARAMS if k == TOP_K else RetrievalParams(k=k))

    embeddings = video_data.get("embeddings")
    lexical = _lexical_scores(query, chunks)
    semantic = None

    if embeddings is not None:
        try:
            query_vector = embed_texts(
                [query], "RETRIEVAL_QUERY", keys=keys, retries=1
            )[0]
            semantic = embeddings @ query_vector
        except Exception as exc:
            print("Embedding search failed, using keyword search:", repr(exc))

    scores = combine_scores(semantic, lexical, params)
    picked = select_indices(scores, semantic, len(chunks), params)

    return [chunks[i] for i in picked]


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


# =========================================================
# CHAT WITH VIDEO (RAG)
# =========================================================

CHAT_PROMPT = ChatPromptTemplate.from_template("""
You are a patient, friendly tutor helping a student clear doubts about ONE
YouTube video titled "{title}".

You are given VIDEO CONTENT (the most relevant parts of the video) and the
recent CHAT HISTORY.

HOW TO ANSWER:
1. Start by answering the question directly in the first one or two lines.
   Do NOT write a label or heading such as "Answer" - just write it naturally.
2. Then explain clearly, step by step, like a good teacher: simple words,
   short paragraphs, bullets or numbered steps where they help. Reuse the
   video's own examples and analogies.
3. Base the answer on the VIDEO CONTENT. Never invent things the video did
   not say and never claim the video said something it did not.
4. If the video covers the doubt only partly, explain the covered part and
   then add a short, clearly labelled extra section (in the response
   language) saying it is extra information from outside the video. If the
   video does not cover the doubt at all, say so clearly and then give a
   short, accurate explanation under the same kind of label.
5. Use CHAT HISTORY to understand follow-up questions (what "it", "this",
   "uska", "isme" refer to).
6. Be precise with definitions, formulas and steps. For a long answer, end
   with a one-line recap.
7. Do not mention "context", "chunks" or "retrieval". Say "video me" /
   "in the video" instead.
8. FORMAT: plain, chat-friendly text. Use short paragraphs and simple bullet
   points that start with "- ". NEVER use tables, "---" lines or "#" headings.
   Use **bold** only for a few key terms.
9. TIMESTAMPS: the VIDEO CONTENT has time markers like [05:32] showing where
   each part is in the video. Tell the student WHEN the topic was discussed,
   e.g. "This is explained at [05:32] in the video". Write every time
   exactly as [MM:SS] (or [H:MM:SS]) and use ONLY markers that appear in the
   VIDEO CONTENT; never guess or invent a time. Mention the 1-3 most
   relevant times and finish with a line like "See in the video: [05:32],
   [07:10]" (translated to the response language). Extra information from
   outside the video gets no timestamp. If the content has no time markers,
   do not mention any time.

RESPONSE LANGUAGE:
English: natural English.
Hindi: natural Hindi in Devanagari.
Hinglish: Hindi-English mix in Roman script.
Keep technical terms in their original form where appropriate.

Selected response language: {language}

CHAT HISTORY:
{history}

VIDEO CONTENT:
{context}

STUDENT'S QUESTION:
{question}

Give a clear, helpful answer that actually clears the doubt.
""")


def _format_history(history) -> str:
    if not history:
        return "(no earlier messages)"

    lines = []
    for item in history[-6:]:
        role = "Student" if item.get("role") == "user" else "Tutor"
        content = str(item.get("content", "")).strip().replace("\n", " ")
        lines.append(f"{role}: {content[:600]}")

    return "\n".join(lines)


# =========================================================
# WHOLE-VIDEO QUESTIONS
# =========================================================
# "What are the main themes?" cannot be answered by the chunks nearest the
# question: every part of the video is equally relevant. Retrieval sent about
# 14% of a video for these (eval/), so the model was summarising ~3% of a long
# video without knowing it. These questions are routed to an evenly spaced
# sample of the whole transcript instead.

GLOBAL_QUESTION_PATTERNS = re.compile(
    r"""
      \b(summari[sz]e|summary|overview|recap|tl;?dr)\b
    | \bmain\s+(theme|topic|point|idea|takeaway|lesson)
    | \bkey\s+(theme|point|takeaway|lesson|message|idea)
    | \boverall\b
    | \bwhat\s+is\s+(this|the)\s+video\s+about
    | \bwhat('?s|\s+is)\s+the\s+video\s+about
    | \bwhole\s+video | \bentire\s+video
    | \bstructure[d]?\s+(of|from)
    | \bwhat\s+does\s+(the\s+)?(speaker|author|he|she|they)\s+want
    | \bconclusion\s+of\s+(this|the)\s+video
    | \bin\s+a\s+nutshell
    """,
    re.IGNORECASE | re.VERBOSE,
)

# How many evenly spaced chunks represent "the whole video". Enough to span
# the arc; small enough to stay inside one Groq call.
OVERVIEW_CHUNKS = 14


def is_global_question(question: str) -> bool:
    """True when a question is about the video as a whole."""
    return bool(GLOBAL_QUESTION_PATTERNS.search(question or ""))


def overview_indices(n_chunks: int, count: int = OVERVIEW_CHUNKS) -> list:
    """Evenly spaced chunk indices covering start to end.

    The first and last chunks are always included: openings state what the
    video will cover and endings state the conclusion, and both matter
    disproportionately for an overview.
    """
    if n_chunks <= 0:
        return []

    if n_chunks <= count:
        return list(range(n_chunks))

    step = (n_chunks - 1) / (count - 1)
    picked = {int(round(i * step)) for i in range(count)}
    picked.add(0)
    picked.add(n_chunks - 1)

    return sorted(picked)


# Fewer raw excerpts are needed when the summary is there too.
OVERVIEW_CHUNKS_WITH_SUMMARY = 8

OVERVIEW_NOTE = (
    "[These excerpts are sampled evenly across the WHOLE video, from "
    "beginning to end, because the question is about the video overall. "
    "They are not consecutive; gaps between them are parts not shown.]"
)

OVERVIEW_NOTE_WITH_SUMMARY = (
    "[The question is about the video as a whole. You are given a SUMMARY "
    "written from the entire transcript, followed by excerpts sampled evenly "
    "across the video. Use the summary for the overall shape and the excerpts "
    "for the speaker's own wording. Keep the [MM:SS] times that appear in "
    "either, and never invent one. If the question asks for a summary, give "
    "the structured summary with its time markers.]"
)


# A follow-up like "explain that again" carries no searchable content on its
# own, so the previous question is prepended before embedding. Length is a
# crude proxy for "this is a follow-up" - see eval/ for how well it works.
FOLLOWUP_MAX_CHARS = 50


def build_search_query(question: str, history=None) -> str:
    """The text actually embedded for retrieval, which may differ from the
    question the user typed."""
    if history and len(question) < FOLLOWUP_MAX_CHARS:
        previous = [h for h in history if h.get("role") == "user"]
        if previous:
            return f"{previous[-1].get('content', '')} {question}".strip()

    return question


def _overview_context(video_id, data, language, keys):
    """Build context for a question about the video as a whole.

    The cached summary is used when one exists because it was written from
    the ENTIRE transcript and already carries timestamps - far better than
    anything retrieval can assemble. Evenly spaced raw excerpts go with it
    so the model can still quote the video's own words.

    Generating the summary here is acceptable because it is cached
    afterwards; the cost is paid once per video and language.
    """
    chunks = data["chunks"]
    summary = None

    try:
        summary = generate_summary(video_id, language, keys=keys)
    except Exception as exc:
        # A rate limit or an empty summary must not break the answer.
        print("Overview: summary unavailable, using sampled chunks:", repr(exc))

    count = OVERVIEW_CHUNKS_WITH_SUMMARY if summary else OVERVIEW_CHUNKS
    parts = [chunks[i] for i in overview_indices(len(chunks), count)]

    if summary:
        parts.insert(
            0,
            "SUMMARY OF THE WHOLE VIDEO (written from the full transcript):\n"
            + summary,
        )
        return parts, OVERVIEW_NOTE_WITH_SUMMARY + "\n\n"

    return parts, OVERVIEW_NOTE + "\n\n"


def ask_question(video_id: str, question: str, language="English",
                 video_url=None, history=None, keys=None) -> str:
    keys = keys or resolve_keys()
    language = validate_language(language)

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()
    data = ensure_loaded(video_id, video_url, keys=keys)

    chunks = data["chunks"]

    if is_global_question(question):
        relevant, note = _overview_context(video_id, data, language, keys)
        print(f"Whole-video question: {len(relevant)} context parts "
              f"from {len(chunks)} chunks.")
    else:
        search_query = build_search_query(question, history)
        relevant = search_chunks(data, search_query, k=TOP_K, keys=keys)
        note = ""

    if not relevant:
        raise ValueError("No relevant video content found.")

    context = note + "\n\n---\n\n".join(relevant)

    payload = {
        "title": data["video"].get("title", "YouTube Video"),
        "language": language,
        "history": _format_history(history),
        "context": context,
        "question": question,
    }

    # Paced like the summary calls: a question asked while a summary is
    # running should wait its turn rather than come back as a 429.
    chain = CHAT_PROMPT | get_llm(keys.groq, CHAT_TOKENS)
    message = invoke_summary_with_retry(
        chain, payload,
        budget_tokens=_estimate_tokens(payload, CHAT_TOKENS),
    )

    return (getattr(message, "content", "") or "").strip()


# =========================================================
# SUMMARY
# =========================================================

def generate_summary(video_id: str, language="English", video_url=None,
                     keys=None) -> str:
    keys = keys or resolve_keys()
    language = validate_language(language)

    data = ensure_loaded(video_id, video_url, keys=keys)

    cached = (data.get("summaries") or {}).get(language)
    if cached:
        print(f"Summary for {video_id} ({language}) served from cache.")
        return cached

    combined = (data.get("notes") or "").strip()

    if not combined:
        raise ValueError("No text is available to summarize.")

    language_instruction = """
    English: natural, simple English.
    Hindi: natural Hindi in Devanagari.
    Hinglish: simple Hindi-English mix in Roman script.
    Keep technical terms in their original form where appropriate.
    """

    chunk_size = SUMMARY_PIECE_CHARS
    pieces = [combined[i:i + chunk_size] for i in range(0, len(combined), chunk_size)]

    if len(pieces) > 1:
        print(f"Summary: {len(combined)} chars -> {len(pieces)} section(s) + 1 merge call.")

    if len(pieces) == 1:
        source_content = pieces[0]
    else:
        chunk_prompt = ChatPromptTemplate.from_template("""
You are extracting accurate study notes from one section of a YouTube video.

Write concise bullet-point notes in {language}.

- Keep important concepts, definitions, examples, steps and components.
- Do not invent information or add facts from outside knowledge.
- Keep the [MM:SS] time markers next to the points they belong to.
- Do not write an introduction or conclusion.
- Use headings and bullets, not tables.
- This is only one section; do not imply it represents the whole video.

SOURCE SECTION:
{content}
""")

        # No StrOutputParser here: the raw message carries Groq's token
        # usage, which the budget needs in order to pace the next call.
        chunk_chain = chunk_prompt | get_llm(keys.groq, SUMMARY_MAP_TOKENS)

        notes_list = []
        for index, piece in enumerate(pieces, start=1):
            payload = {"content": piece, "language": language}
            message = invoke_summary_with_retry(
                chunk_chain, payload,
                budget_tokens=_estimate_tokens(payload, SUMMARY_MAP_TOKENS),
            )
            notes = (getattr(message, "content", "") or "").strip()
            notes_list.append(f"VIDEO SECTION {index} NOTES:\n{notes}")

        source_content = "\n\n".join(notes_list)

    final_prompt = ChatPromptTemplate.from_template("""
You are a professional YouTube video summarizer and study-notes creator.

Create a concise, well-organized, POINT-WISE summary in {language}.

STRICT FORMATTING RULES:
- Return Markdown headings, numbered lists and bullet points.
- Never use tables.
- Never write long paragraphs.
- Use short, clear, useful points.
- Do not output HTML tags such as <br>.
- Use **bold** only for important terms; do not escape Markdown characters.
- Where the source has [MM:SS] time markers, put the start time like
  [05:32] in each main topic heading. Never invent times.
- Do not invent names, definitions, examples, facts or components.
- Do not repeat the same information in multiple sections.
- Summarize only what the supplied source supports.

FOLLOW THIS OUTPUT STRUCTURE:

## 1. Video Overview
- Give 2-4 short bullet points.

## 2. Main Topics Covered
- List important topics in the order they appear.
- Use a short bold topic heading with 1-3 concise bullet points under it.

## 3. Key Learning Points
- Give the main concepts as numbered or bulleted points, explained briefly.

## 4. Important Terms / Components
- List important terms or names and explain them briefly.

## 5. Conclusion
- Give 2-3 short bullet points.

LANGUAGE:
{language_instruction}

Selected response language: {language}

VIDEO NOTES / SOURCE:
{content}
""")

    payload = {
        "content": source_content,
        "language": language,
        "language_instruction": language_instruction,
    }

    final_chain = final_prompt | get_llm(keys.groq, SUMMARY_TOKENS)
    message = invoke_summary_with_retry(
        final_chain, payload,
        budget_tokens=_estimate_tokens(payload, SUMMARY_TOKENS),
    )
    summary = (getattr(message, "content", "") or "").strip()

    if not summary:
        # Empty answer = token budget used up by thinking. Retry with more room.
        print("Summary came back empty, retrying with a bigger token limit...")
        big_chain = final_prompt | get_llm(keys.groq, SUMMARY_TOKENS_BIG)
        message = invoke_summary_with_retry(
            big_chain, payload,
            budget_tokens=_estimate_tokens(payload, SUMMARY_TOKENS_BIG),
        )
        summary = (getattr(message, "content", "") or "").strip()

    if not summary:
        raise ValueError("The summary could not be generated. Please try again in a moment.")

    data.setdefault("summaries", {})[language] = summary
    _save_to_disk(video_id, data)

    return summary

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

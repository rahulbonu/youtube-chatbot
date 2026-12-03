
import os
import threading
import time
from collections import defaultdict, deque
from typing import List, Literal, Optional
 
from fastapi import FastAPI, HTTPException, Path, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
 
from youtube_chatbot import (
    start_load_job,
    needs_processing,
    extract_video_id,
    get_job_status,
    list_gemini_models,
    ask_question,
    generate_summary,
    resolve_keys,
    validate_keys,
    ALLOW_SERVER_KEYS,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    SUPADATA_API_KEY,
)
 
 
# =========================================
# 1. FASTAPI APPLICATION
# =========================================
 
app = FastAPI(
    title="YouTube AI Chatbot",
    description="Paste a YouTube link and chat with the video (RAG).",
    version="4.0.0",
)
 
 
# =========================================
# 2. CORS CONFIGURATION
# =========================================
 
# The local dev servers are always allowed. Add your deployed frontend by
# setting ALLOWED_ORIGINS to its full address, for example
#     ALLOWED_ORIGINS=https://my-site.netlify.app
# Separate several addresses with commas. Include the https:// and no
# trailing slash, or the browser will not match it.
LOCAL_ORIGINS = [
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "http://127.0.0.1:5501",
    "http://localhost:5501",
]

EXTRA_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=LOCAL_ORIGINS + EXTRA_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
 
 
# =========================================
# 2b. USAGE LIMITS (protect the free API quotas)
# =========================================
# Soft, in-memory limits per visitor (IP). They reset when the server restarts.
# Change them from Render > Environment without touching the code.
# A value of 0 turns that limit off.
 
LIMIT_VIDEOS_PER_DAY = int(os.getenv("LIMIT_VIDEOS_PER_DAY", "5"))
LIMIT_CHATS_PER_HOUR = int(os.getenv("LIMIT_CHATS_PER_HOUR", "30"))
LIMIT_SUMMARIES_PER_HOUR = int(os.getenv("LIMIT_SUMMARIES_PER_HOUR", "10"))
GLOBAL_VIDEOS_PER_DAY = int(os.getenv("GLOBAL_VIDEOS_PER_DAY", "30"))
 
_HITS = defaultdict(deque)
_HITS_LOCK = threading.Lock()
 
 
def _client_ip(http_request: Request) -> str:
    forwarded = http_request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return http_request.client.host if http_request.client else "unknown"
 
 
def _check_limit(key: str, limit: int, window_seconds: int, message: str):
    if limit <= 0:
        return
 
    now = time.time()
 
    with _HITS_LOCK:
        hits = _HITS[key]
 
        while hits and now - hits[0] > window_seconds:
            hits.popleft()
 
        if len(hits) >= limit:
            retry_after = int(window_seconds - (now - hits[0])) + 1
            raise HTTPException(
                status_code=429,
                detail=message,
                headers={"Retry-After": str(retry_after)},
            )
 
        hits.append(now)
 
        # Keep memory small: forget visitors with no recent activity.
        if len(_HITS) > 5000:
            for stale in [k for k, v in _HITS.items() if not v]:
                del _HITS[stale]
 
 
# =========================================
# 2c. PER-REQUEST API KEYS ("bring your own key")
# =========================================
# Visitors send their own keys in request headers rather than the body, so the
# keys never end up in request-body logs and the same mechanism works for GET
# and POST. Keys are used for the one request and never stored.

GROQ_KEY_HEADER = "X-Groq-Key"
GEMINI_KEY_HEADER = "X-Gemini-Key"
MAX_KEY_LENGTH = 300


def _header_key(http_request: Request, name: str):
    value = (http_request.headers.get(name) or "").strip()

    if len(value) > MAX_KEY_LENGTH:
        raise HTTPException(status_code=400, detail="API key looks too long.")

    return value or None


def _request_keys(http_request: Request):
    """Keys for this request: the visitor's own, else .env if allowed."""
    return resolve_keys(
        _header_key(http_request, GROQ_KEY_HEADER),
        _header_key(http_request, GEMINI_KEY_HEADER),
    )


def _is_byok(http_request: Request) -> bool:
    """True when the visitor supplied at least one key of their own.

    Those requests spend the visitor's quota, not the owner's, so the usage
    limits below do not apply to them.
    """
    return bool(
        _header_key(http_request, GROQ_KEY_HEADER)
        or _header_key(http_request, GEMINI_KEY_HEADER)
    )


def _raise_if_key_problem(exc):
    """Turn a provider auth error into a clear 401 the UI can act on."""
    text = str(exc).lower()

    looks_like_bad_key = (
        "401" in text
        or "unauthor" in text
        or "invalid api key" in text
        or "api_key_invalid" in text
        or "api key not valid" in text
        or "no api key" in text
        or "permission_denied" in text
    )

    if looks_like_bad_key:
        raise HTTPException(
            status_code=401,
            detail="That API key is missing or not valid. Check your keys on "
                   "the API Keys tab.",
        )


def _enforce_video_limits(http_request: Request):
    _check_limit(
        "videos:global", GLOBAL_VIDEOS_PER_DAY, 86400,
        "This site has reached its shared free limit for today. "
        "Please try again tomorrow.",
    )
    _check_limit(
        f"videos:{_client_ip(http_request)}", LIMIT_VIDEOS_PER_DAY, 86400,
        f"You can load {LIMIT_VIDEOS_PER_DAY} new videos per day. Please try "
        "again tomorrow. Videos you have already loaded can still be opened.",
    )
 
 
# =========================================
# 3. REQUEST MODELS
# =========================================
 
Language = Literal["English", "Hindi", "Hinglish"]
 
 
class HistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)
 
 
class VideoRequest(BaseModel):
    video_url: str = Field(min_length=10)
    language: Language = "English"
 
 
class ChatRequest(BaseModel):
    video_id: str = Field(min_length=11, max_length=11)
    question: str = Field(min_length=1, max_length=2000)
    language: Language = "English"
    video_url: Optional[str] = None
    history: List[HistoryItem] = Field(default_factory=list, max_length=12)
 
 
class SummaryRequest(BaseModel):
    video_id: str = Field(min_length=11, max_length=11)
    language: Language = "English"
    video_url: Optional[str] = None


class ValidateKeysRequest(BaseModel):
    groq_api_key: Optional[str] = Field(default=None, max_length=300)
    gemini_api_key: Optional[str] = Field(default=None, max_length=300)
 
 
# =========================================
# 4. HOME + HEALTH
# =========================================
 
@app.get("/")
def home():
    return {
        "status": "success",
        "message": "YouTube AI Chatbot RAG API is running!",
    }
 
 
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "YouTube AI Chatbot RAG",
        "gemini_configured": bool(GEMINI_API_KEY),
        "groq_configured": bool(GROQ_API_KEY),
        "supadata_configured": bool(SUPADATA_API_KEY),
        "allow_server_keys": ALLOW_SERVER_KEYS,
        "keys_required": not ALLOW_SERVER_KEYS,
        "limits": {
            "videos_per_day": LIMIT_VIDEOS_PER_DAY,
            "chats_per_hour": LIMIT_CHATS_PER_HOUR,
            "summaries_per_hour": LIMIT_SUMMARIES_PER_HOUR,
            "global_videos_per_day": GLOBAL_VIDEOS_PER_DAY,
        },
        "gemini_model": GEMINI_MODEL,
    }
 
 
@app.get("/api/gemini-models")
def gemini_models(http_request: Request):
    """Shows which Gemini model names work with your key (for GEMINI_MODEL)."""
    try:
        return {
            "configured_model": GEMINI_MODEL,
            "available_models": list_gemini_models(_request_keys(http_request)),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not list models: {exc}")
 
 
# =========================================
# 4b. VALIDATE API KEYS (for the "API Keys" tab)
# =========================================

@app.post("/api/validate-keys")
def check_keys(request: ValidateKeysRequest, http_request: Request):
    """Check the visitor's keys with one cheap call each, before they save them.

    This is the only endpoint that takes keys in the body, because the tab is
    testing them rather than using them. Nothing is stored server-side.
    """
    _check_limit(
        f"validate:{_client_ip(http_request)}", 20, 3600,
        "Too many key checks. Please wait a few minutes and try again.",
    )

    if not request.groq_api_key and not request.gemini_api_key:
        raise HTTPException(status_code=400, detail="No keys supplied.")

    results = validate_keys(request.groq_api_key, request.gemini_api_key)

    return {
        "status": "success",
        "results": results,
        "all_valid": all(
            r.get("valid") for r in results.values() if not r.get("skipped")
        ),
    }


# =========================================
# 5. LOAD YOUTUBE VIDEO (background job + status polling)
# =========================================
 
def _status_payload(video_id: str) -> dict:
    status = get_job_status(video_id)
 
    payload = {
        "status": "success",
        "video_id": video_id,
        "state": status["state"],
        "stage": status.get("stage"),
        "error": status.get("error"),
        "summary": None,
        "summary_error": None,
    }
 
    if status["state"] == "done":
        data = status["data"]
        payload.update({
            "video": data["video"],
            "source": data["source"],
            "chunks_indexed": len(data["chunks"]),
        })
 
    return payload
 
 
@app.post("/api/load-video")
def load_youtube_video(request: VideoRequest, http_request: Request):
    try:
        video_id = extract_video_id(request.video_url)  # ValueError -> 400
 
        # Only a really new video spends quota; cached ones are free.
        # Visitors using their own keys spend their own quota, so the site
        # limits do not apply to them.
        if needs_processing(video_id) and not _is_byok(http_request):
            _enforce_video_limits(http_request)

        job = start_load_job(
            request.video_url,
            keys=_request_keys(http_request),
            answer_language=request.language,
        )
        return _status_payload(job["video_id"])
 
    except HTTPException:
        raise
 
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
 
    except Exception as exc:
        print("Video loading error:", repr(exc))
        _raise_if_key_problem(exc)
        raise HTTPException(
            status_code=500,
            detail=f"Video loading failed: {str(exc)}",
        )
 
 
@app.get("/api/load-status/{video_id}")
def load_status(video_id: str = Path(min_length=11, max_length=11)):
    return _status_payload(video_id)
 
 
# =========================================
# 7. SUMMARY
# =========================================
 
@app.post("/api/summary")
def video_summary(request: SummaryRequest, http_request: Request):
    if not _is_byok(http_request):
        _check_limit(
            f"summary:{_client_ip(http_request)}", LIMIT_SUMMARIES_PER_HOUR, 3600,
            f"You can create {LIMIT_SUMMARIES_PER_HOUR} summaries per hour. "
            "Please wait a little and try again.",
        )

    try:
        summary = generate_summary(
            request.video_id,
            request.language,
            video_url=request.video_url,
            keys=_request_keys(http_request),
        )
 
        return {
            "status": "success",
            "summary": summary,
            "language": request.language,
        }
 
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
 
    except Exception as exc:
        print("Summary error:", repr(exc))
        _raise_if_key_problem(exc)
        raise HTTPException(
            status_code=502,
            detail=f"Summary generation failed: {str(exc)}",
        )
 
 
# =========================================
# 8. CHAT WITH VIDEO
# =========================================
 
@app.post("/api/chat")
def chat_with_video(request: ChatRequest, http_request: Request):
    if not _is_byok(http_request):
        _check_limit(
            f"chat:{_client_ip(http_request)}", LIMIT_CHATS_PER_HOUR, 3600,
            f"You can ask {LIMIT_CHATS_PER_HOUR} questions per hour. "
            "Please wait a little and try again.",
        )
 
    try:
        answer = ask_question(
            video_id=request.video_id,
            question=request.question,
            language=request.language,
            video_url=request.video_url,
            history=[
                {"role": item.role, "content": item.content}
                for item in request.history
            ],
            keys=_request_keys(http_request),
        )
 
        return {
            "status": "success",
            "question": request.question,
            "answer": answer,
            "language": request.language,
        }
 
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
 
    except Exception as exc:
        print("Chat error:", repr(exc))
        _raise_if_key_problem(exc)
 
        if "rate_limit" in str(exc).lower():
            raise HTTPException(
                status_code=429,
                detail="Groq rate limit reached. Please wait and retry.",
            )
 
        raise HTTPException(
            status_code=502,
            detail="AI response generation failed. Please try again.",
        )
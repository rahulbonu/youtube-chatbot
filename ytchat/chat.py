"""Answering questions about a video.

Two routes: retrieval for specific questions, and a spread of the whole
video plus its summary for questions about the video as a whole.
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
from .keys import resolve_keys, get_llm
from .helpers import format_timestamp, validate_language
from .index import *
from .storage import *
from .summary import generate_summary
from .budget import CHAT_TOKENS, _estimate_tokens, invoke_summary_with_retry
from .loader import ensure_loaded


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

"""Writing the timestamped summary, and caching it per language.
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
from .helpers import format_timestamp
from .storage import *
from .index import *
from .budget import (
    SUMMARY_MAP_TOKENS,
    SUMMARY_PIECE_CHARS,
    SUMMARY_TOKENS,
    SUMMARY_TOKENS_BIG,
    _estimate_tokens,
    invoke_summary_with_retry,
)
from .helpers import validate_language
from .loader import ensure_loaded
from .storage import _save_to_disk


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

"""Chunking, embeddings and hybrid search.

No local ML model: embeddings come from the Gemini API so the service fits
in a small server. The retrieval parameters here are the ones eval/ sweeps.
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
from .keys import resolve_keys, get_gemini_client
from .helpers import format_timestamp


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

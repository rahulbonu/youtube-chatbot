"""Retrieval scoring and chunk selection.

These are the decisions that determine whether the model ever sees the
right passage. The eval harness measures how well they work on real
videos; these tests pin down the rules themselves, which a sweep can
silently violate.
"""

import numpy as np
import pytest

from youtube_chatbot import (
    DEFAULT_PARAMS,
    RetrievalParams,
    combine_scores,
    select_indices,
)


class TestCombineScores:
    def test_blends_both_signals_by_their_weights(self):
        semantic = np.array([1.0, 0.0])
        lexical = np.array([0.0, 1.0])
        params = RetrievalParams(semantic_weight=0.7, lexical_weight=0.3)

        scores = combine_scores(semantic, lexical, params)

        # Normalisation maps each signal to 0..1, so the weights come
        # through directly.
        assert scores[0] == pytest.approx(0.7)
        assert scores[1] == pytest.approx(0.3)

    def test_falls_back_to_keywords_when_embeddings_are_unavailable(self):
        # Gemini being down must degrade retrieval, not break it.
        lexical = np.array([0.2, 0.9, 0.5])
        scores = combine_scores(None, lexical, DEFAULT_PARAMS)
        assert np.array_equal(scores, lexical)

    def test_a_passage_strong_on_both_signals_outranks_one_strong_on_either(self):
        semantic = np.array([1.0, 1.0, 0.0])
        lexical = np.array([1.0, 0.0, 1.0])

        scores = combine_scores(semantic, lexical, DEFAULT_PARAMS)

        assert scores[0] > scores[1]
        assert scores[0] > scores[2]


class TestSelectIndices:
    def _params(self, **kwargs):
        base = dict(score_floor=0.6, min_semantic=0.65, neighbour_radius=0,
                    expand_top_n=0, max_chunks=10, k=8)
        base.update(kwargs)
        return RetrievalParams(**base)

    def test_returns_nothing_for_an_empty_video(self):
        assert select_indices(np.array([]), None, 0, self._params()) == []

    def test_results_come_back_in_video_order(self):
        # The model reads the context top to bottom, so chunks must be in
        # the order they were spoken, not in score order.
        scores = np.array([0.9, 0.2, 1.0, 0.95])
        semantic = np.full(4, 0.9)

        picked = select_indices(scores, semantic, 4, self._params())

        assert picked == sorted(picked)

    def test_weak_matches_are_dropped_rather_than_padded_to_k(self):
        # This is what lets the app say "the video does not cover that"
        # instead of answering from loosely related text.
        scores = np.array([1.0, 0.95, 0.1, 0.05, 0.02])
        semantic = np.full(5, 0.9)

        picked = select_indices(scores, semantic, 5, self._params())

        assert set(picked) == {0, 1}

    def test_a_barely_related_best_match_sends_one_chunk_only(self):
        # Every chunk scores well against the others, but nothing is
        # actually about the question.
        scores = np.array([1.0, 0.99, 0.98])
        semantic = np.full(3, 0.20)   # below min_semantic

        picked = select_indices(scores, semantic, 3, self._params())

        assert len(picked) == 1

    def test_neighbours_of_the_top_hit_are_included(self):
        # Explanations run across chunk boundaries, so the chunks either
        # side of the best hit are worth the extra context.
        scores = np.array([0.1, 0.1, 1.0, 0.1, 0.1])
        semantic = np.full(5, 0.9)

        picked = select_indices(
            scores, semantic, 5,
            self._params(neighbour_radius=1, expand_top_n=1),
        )

        assert {1, 2, 3} <= set(picked)

    def test_expansion_never_runs_off_either_end(self):
        scores = np.array([1.0, 0.1, 0.1])
        semantic = np.full(3, 0.9)

        picked = select_indices(
            scores, semantic, 3,
            self._params(neighbour_radius=2, expand_top_n=1),
        )

        assert all(0 <= i < 3 for i in picked)

    def test_context_never_exceeds_max_chunks(self):
        # The cap is what keeps a request inside Groq's token budget.
        n = 40
        scores = np.linspace(1.0, 0.99, n)
        semantic = np.full(n, 0.9)

        picked = select_indices(
            scores, semantic, n,
            self._params(k=20, max_chunks=6, neighbour_radius=2, expand_top_n=3),
        )

        assert len(picked) <= 6

    def test_no_duplicate_chunks_after_expansion(self):
        # Overlapping neighbourhoods must not send the same text twice.
        scores = np.array([1.0, 0.99, 0.98, 0.1])
        semantic = np.full(4, 0.9)

        picked = select_indices(
            scores, semantic, 4,
            self._params(neighbour_radius=1, expand_top_n=3),
        )

        assert len(picked) == len(set(picked))

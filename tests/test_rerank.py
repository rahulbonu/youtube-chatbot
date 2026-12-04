"""Reranking: the second pass over the strongest candidates.

The first pass is recall-oriented and reliably gets the right chunk into
the top few. This pass reorders that shortlist using sharper lexical
evidence than the bag-of-words overlap the first pass uses.
"""

import numpy as np
import pytest

from ytchat.index import (
    RetrievalParams,
    _bm25_scores,
    _phrase_scores,
    _token_list,
    rerank_scores,
    select_indices,
)


def params(**kwargs):
    base = dict(rerank=True, rerank_depth=5, rerank_weight=0.5, phrase_weight=0.0)
    base.update(kwargs)
    return RetrievalParams(**base)


class TestRerankScores:
    def test_disabled_is_exactly_the_identity(self):
        base = np.array([0.9, 0.4, 0.7], dtype="float32")
        out = rerank_scores(base, "anything", ["a", "b", "c"],
                            params(rerank=False))
        assert np.array_equal(out, base)

    def test_an_empty_video_is_handled(self):
        out = rerank_scores(np.array([], dtype="float32"), "q", [], params())
        assert out.size == 0

    def test_only_the_shortlist_is_touched(self):
        # Chunks outside the reconsidered set keep their original score, so
        # the first pass's recall cannot be undone by the second.
        base = np.array([0.9, 0.8, 0.7, 0.2, 0.1], dtype="float32")
        chunks = ["alpha beta", "gamma delta", "epsilon", "zeta", "eta"]

        out = rerank_scores(base, "alpha", chunks, params(rerank_depth=2))

        assert out[2] == pytest.approx(base[2])
        assert out[3] == pytest.approx(base[3])
        assert out[4] == pytest.approx(base[4])

    def test_rewritten_scores_stay_inside_the_original_range(self):
        # This is the rule that matters most. select_indices keeps chunks
        # scoring within score_floor of the best, so the GAPS between scores
        # decide how much context is sent. An earlier version rewrote the
        # shortlist as evenly spaced ranks, which preserved the order but
        # destroyed the spacing: recall@3 fell 100% -> 94% and two-passage
        # questions 80% -> 60%.
        base = np.array([0.95, 0.92, 0.90, 0.30], dtype="float32")
        chunks = ["world cup cricket", "football season", "cricket bat", "unrelated"]

        out = rerank_scores(base, "cricket world cup", chunks,
                            params(rerank_depth=3))

        shortlist = out[:3]
        assert shortlist.min() >= base[:3].min() - 1e-6
        assert shortlist.max() <= base[:3].max() + 1e-6

    def test_a_better_lexical_match_can_be_promoted(self):
        # Near-identical first-pass scores, but only one chunk actually
        # contains the rare term.
        base = np.array([0.90, 0.89, 0.88], dtype="float32")
        chunks = [
            "the speaker talks about general things here",
            "this part explains the chronotype in detail",
            "more general discussion of other matters",
        ]

        out = rerank_scores(base, "what is a chronotype", chunks,
                            params(rerank_weight=1.0))

        assert int(np.argmax(out)) == 1

    def test_reranking_does_not_change_how_many_chunks_are_selected(self):
        # Scale is preserved, so the relevance floor behaves the same way.
        base = np.array([0.95, 0.92, 0.90, 0.30, 0.20], dtype="float32")
        chunks = ["cricket world cup", "football", "cricket bat", "x", "y"]
        semantic = np.full(5, 0.9)
        p = params(rerank_depth=3, score_floor=0.6, min_semantic=0.65,
                   neighbour_radius=0, expand_top_n=0, k=5)

        before = select_indices(base, semantic, 5, p)
        after = select_indices(rerank_scores(base, "cricket world cup", chunks, p),
                               semantic, 5, p)

        assert len(after) == len(before)


class TestBM25:
    def _score(self, query, texts):
        toks = [_token_list(t) for t in texts]
        avg = sum(len(t) for t in toks) / len(toks)
        df = {}
        for t in toks:
            for term in set(t):
                df[term] = df.get(term, 0) + 1
        return _bm25_scores(query, toks, avg, df, len(toks))

    def test_rare_words_outweigh_common_ones(self):
        # The plain overlap score counts "the" as heavily as "chronotype".
        scores = self._score("the chronotype", [
            "the chronotype is explained",
            "the the the the the the",
        ])
        assert scores[0] > scores[1]

    def test_a_long_chunk_cannot_win_on_length_alone(self):
        scores = self._score("cricket", [
            "cricket",
            "cricket " + "filler words about nothing " * 20,
        ])
        assert scores[0] > scores[1]

    def test_a_term_appearing_twice_beats_once(self):
        scores = self._score("cricket", [
            "cricket cricket discussion",
            "cricket discussion here",
        ])
        assert scores[0] > scores[1]

    def test_a_question_of_only_stopwords_scores_nothing(self):
        scores = self._score("what is the", ["what is the thing", "other text"])
        assert not scores.any()


class TestPhraseScores:
    def test_adjacent_words_score_above_scattered_ones(self):
        toks = [_token_list("they discussed the world cup at length"),
                _token_list("the world is big and the cup is small")]
        scores = _phrase_scores("world cup", toks)
        assert scores[0] > scores[1]

    def test_a_single_word_question_has_no_pairs(self):
        scores = _phrase_scores("cricket", [_token_list("cricket match")])
        assert not scores.any()

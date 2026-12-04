"""Question routing, overview coverage, follow-ups and video segmenting.

Routing decides whether a question is answered from a few retrieved
passages or from the whole video. Getting it wrong is invisible in the
UI: the answer still appears, it is just built from the wrong material.
"""

import pytest

from youtube_chatbot import (
    MAX_VIDEO_SECONDS,
    SEGMENT_SECONDS,
    build_search_query,
    is_global_question,
    overview_indices,
    plan_segments,
)


class TestIsGlobalQuestion:
    @pytest.mark.parametrize("question", [
        "summarise the video",
        "summarize this video",
        "What is the main theme?",
        "what are the main topics covered",
        "give me an overview",
        "what is this video about",
        "What are the key takeaways?",
    ])
    def test_whole_video_questions_are_recognised(self, question):
        assert is_global_question(question)

    @pytest.mark.parametrize("question", [
        "what is a chronotype",
        "why does grayscale reduce phone use",
        "what did he say about notifications at the start",
        "how many IPL titles",
    ])
    def test_specific_questions_go_to_normal_retrieval(self, question):
        # A false positive here is expensive: a narrow question would be
        # answered from a thin spread of the whole video instead of the
        # passage that actually covers it.
        assert not is_global_question(question)

    @pytest.mark.parametrize("question", ["", None])
    def test_empty_input_is_not_global(self, question):
        assert not is_global_question(question)


class TestOverviewIndices:
    def test_short_videos_return_every_chunk(self):
        assert overview_indices(5, count=14) == [0, 1, 2, 3, 4]

    def test_no_chunks_means_no_indices(self):
        assert overview_indices(0) == []

    def test_always_includes_the_opening_and_the_ending(self):
        # Openings state what the video will cover and endings state the
        # conclusion; an overview that misses either reads as truncated.
        picked = overview_indices(100, count=10)
        assert picked[0] == 0
        assert picked[-1] == 99

    def test_indices_are_sorted_unique_and_in_range(self):
        picked = overview_indices(57, count=14)
        assert picked == sorted(set(picked))
        assert all(0 <= i < 57 for i in picked)

    def test_coverage_is_spread_across_the_whole_video(self):
        # Evenly spaced, so no third of the video is left unrepresented.
        picked = overview_indices(90, count=10)
        thirds = [0, 0, 0]
        for i in picked:
            thirds[min(i * 3 // 90, 2)] += 1
        assert all(t > 0 for t in thirds)

    def test_never_returns_more_than_asked_for_plus_the_endpoints(self):
        picked = overview_indices(200, count=8)
        assert len(picked) <= 10


class TestBuildSearchQuery:
    def test_a_standalone_question_is_embedded_as_typed(self):
        assert build_search_query("what is a chronotype") == "what is a chronotype"

    def test_a_short_followup_carries_the_previous_question(self):
        # "why?" has no searchable content of its own.
        history = [
            {"role": "user", "content": "what is a chronotype"},
            {"role": "assistant", "content": "A chronotype is..."},
        ]
        assert build_search_query("why?", history) == "what is a chronotype why?"

    def test_a_long_question_is_treated_as_standalone(self):
        question = (
            "can you explain in detail how the speaker justifies comparing "
            "IPL titles to World Cup wins"
        )
        history = [{"role": "user", "content": "who is the speaker"}]
        assert build_search_query(question, history) == question

    def test_only_the_users_own_previous_question_is_used(self):
        history = [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "an answer full of other words"},
            {"role": "user", "content": "second question"},
        ]
        assert build_search_query("why?", history) == "second question why?"

    def test_no_history_means_no_prefix(self):
        assert build_search_query("why?", []) == "why?"
        assert build_search_query("why?", None) == "why?"


class TestPlanSegments:
    def test_a_short_video_is_one_segment(self):
        assert plan_segments(300) == [(0, 300)]

    def test_segments_cover_the_whole_video_without_gaps_or_overlap(self):
        for duration in (600, 3600, 7200, MAX_VIDEO_SECONDS):
            segments = plan_segments(duration)
            assert segments[0][0] == 0
            assert segments[-1][1] == duration
            for (_, end), (next_start, _) in zip(segments, segments[1:]):
                assert end == next_start

    def test_no_tiny_trailing_segment(self):
        # A 10-second final clip would cost a whole Gemini call for almost
        # no transcript, so short remainders are folded into the previous
        # segment instead.
        segments = plan_segments(SEGMENT_SECONDS + 60)
        assert len(segments) == 1

    def test_zero_length_video_produces_nothing(self):
        assert plan_segments(0) == []

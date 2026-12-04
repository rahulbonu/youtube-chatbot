"""URL parsing and time formatting.

These are the functions every request touches first, and the ones most
likely to break quietly: a wrong video ID fails loudly, but a timestamp
that is off by an hour just sends the viewer to the wrong moment.
"""

import pytest

from youtube_chatbot import (
    extract_video_id,
    format_iso_duration,
    format_timestamp,
    iso_to_seconds,
    validate_language,
)


class TestExtractVideoId:
    @pytest.mark.parametrize("url", [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com/watch?v=dQw4w9WgXcQ",
        "https://m.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
        "https://www.youtube.com/live/dQw4w9WgXcQ",
        "  https://youtu.be/dQw4w9WgXcQ  ",
    ])
    def test_accepts_every_youtube_link_shape(self, url):
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_keeps_extra_query_parameters_out_of_the_id(self):
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s&list=PL123"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    @pytest.mark.parametrize("url", [
        "",
        "not a url",
        "https://vimeo.com/123456",
        "https://www.youtube.com/watch?v=tooshort",
        "https://www.youtube.com/watch?v=waaaaaaaaaytoolong",
        "https://www.youtube.com/watch",
        "https://youtu.be/",
        # Lookalike host: must not be treated as YouTube.
        "https://youtube.com.evil.test/watch?v=dQw4w9WgXcQ",
    ])
    def test_rejects_anything_else(self, url):
        with pytest.raises(ValueError):
            extract_video_id(url)


class TestFormatTimestamp:
    @pytest.mark.parametrize("seconds,expected", [
        (0, "00:00"),
        (5, "00:05"),
        (65, "01:05"),
        (599, "09:59"),
        (600, "10:00"),
        (3599, "59:59"),
        (3600, "1:00:00"),
        (3661, "1:01:01"),
        (7322, "2:02:02"),
    ])
    def test_formats_as_mmss_until_an_hour_then_hmmss(self, seconds, expected):
        assert format_timestamp(seconds) == expected

    @pytest.mark.parametrize("value", [None, -5, "", 0.0])
    def test_missing_or_negative_times_render_as_zero(self, value):
        # Timestamps are rendered inside answers; a crash here would lose a
        # whole response over one missing marker.
        assert format_timestamp(value) == "00:00"

    @pytest.mark.parametrize("value", ["90", "90.4", 90, 90.4])
    def test_accepts_numbers_in_either_form(self, value):
        # Transcript offsets arrive from JSON, so they may be strings.
        assert format_timestamp(value) == "01:30"

    def test_truncates_rather_than_rounds(self):
        # 89.9s is still inside the 89th second of the video.
        assert format_timestamp(89.9) == "01:29"


class TestIsoDurations:
    @pytest.mark.parametrize("iso,pretty,seconds", [
        ("PT30S", "0:30", 30),
        ("PT5M", "5:00", 300),
        ("PT5M30S", "5:30", 330),
        ("PT1H", "1:00:00", 3600),
        ("PT2H52M11S", "2:52:11", 10331),
    ])
    def test_parses_youtube_duration_format(self, iso, pretty, seconds):
        assert format_iso_duration(iso) == pretty
        assert iso_to_seconds(iso) == seconds

    @pytest.mark.parametrize("value", [None, "", "garbage"])
    def test_unparseable_duration_is_not_fatal(self, value):
        assert iso_to_seconds(value) is None
        assert format_iso_duration(value) == (value or "")


class TestValidateLanguage:
    @pytest.mark.parametrize("language", ["English", "Hindi", "Hinglish"])
    def test_accepts_supported_languages(self, language):
        assert validate_language(language) == language

    @pytest.mark.parametrize("language", ["english", "French", "", None])
    def test_rejects_everything_else(self, language):
        with pytest.raises(ValueError):
            validate_language(language)

import pytest

from scripts.sample_video_frames import fps_passthrough_args


@pytest.mark.parametrize("version_text, expected", [
    ("ffmpeg version 4.4.2-0ubuntu0.22.04.1 Copyright (c) 2000-2021", ["-vsync", "0"]),
    ("ffmpeg version 5.0.1 Copyright (c) 2000-2022", ["-fps_mode", "passthrough"]),
    ("ffmpeg version 7.0.2 Copyright (c) 2000-2024", ["-fps_mode", "passthrough"]),
])
def test_passthrough_flag_matches_ffmpeg_generation(version_text, expected):
    assert fps_passthrough_args(version_text) == expected


def test_unknown_version_banner_fails_loudly():
    with pytest.raises(ValueError, match="FFmpeg version"):
        fps_passthrough_args("not an ffmpeg build")

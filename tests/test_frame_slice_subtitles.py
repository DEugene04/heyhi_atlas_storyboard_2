"""
Subtitles in the frame slice pipeline: when each caption shows (measured on real, tiny ffmpeg audio), what is left
out, that the renderer's shared guards apply, the burn pass on real ffmpeg output, and the API option.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import frame_slice
from bench import h3_three_frame_pipeline as h3

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _scene(sid="scene1_shot1", **kw):
    return {**{"id": sid, "kind": "action", "voice": "narrator", "start": "s", "middle": "m", "end": "e",
               "motion_a": "A coin drops.", "motion_b": "The jar fills.",
               "line_a": "Saving starts small.", "line_b": "Then it grows."}, **kw}


def _data(*scenes):
    return {"style": "photoreal", "look": "realistic", "language": "English", "scenes": list(scenes or [_scene()])}


def _sound(path: Path, lead: float, speech: float, total: float = 5.0) -> Path:
    """A 5 s wav that is quiet for `lead` seconds, then a tone for `speech` seconds, then quiet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tail = round(total - lead - speech, 3)
    parts = [("anullsrc=r=24000:cl=mono", lead), (f"sine=frequency=300", speech), ("anullsrc=r=24000:cl=mono", tail)]
    parts = [(src, secs) for src, secs in parts if secs > 0]
    inputs = [x for src, secs in parts for x in ("-f", "lavfi", "-t", str(secs), "-i", src)]
    labels = "".join(f"[{i}]" for i in range(len(parts)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", f"{labels}concat=n={len(parts)}:v=0:a=1",
                    "-ar", "24000", "-ac", "1", str(path)], check=True)
    return path


def _clip(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x335577:size=320x180:rate=24:duration=5",
                    "-f", "webm", str(path)], check=True)
    return path


def _args(**kw):
    return Namespace(**{**dict(execute=False, seconds=5.0, clip_seconds=5.0, voice=None, music=None, music_volume=0.1,
                               sfx_volume=0.2, subtitles="boxed", output_resolution="720P"), **kw})


# ------------------------------------------------------------------ when a caption shows
@needs_ffmpeg
def test_speech_span_is_where_the_first_word_starts_and_the_last_ends(tmp_path):
    first, last = h3.speech_span(_sound(tmp_path / "a.wav", lead=0.5, speech=2.0))
    assert first == pytest.approx(0.5, abs=0.05) and last == pytest.approx(2.5, abs=0.05)


@needs_ffmpeg
def test_a_caption_shows_while_its_half_is_spoken_on_the_whole_videos_timeline(tmp_path):
    d = _data(_scene("scene1_shot1"), _scene("scene1_shot2", line_a="Second shot.", line_b="Last words."))
    _sound(h3.narration_path(tmp_path, "scene1_shot1", "b"), lead=0.5, speech=2.0)    # half index 1
    _sound(h3.narration_path(tmp_path, "scene1_shot2", "a"), lead=1.0, speech=3.0)    # half index 2
    (a1, b1, t1), (a2, b2, t2) = h3.caption_cues(d, tmp_path, 5.0)
    assert (t1, t2) == ("Then it grows.", "Second shot.")
    assert a1 == pytest.approx(5500, abs=60) and b1 == pytest.approx(7500, abs=60)      # 5 s + 0.5 .. 5 s + 2.5
    assert a2 == pytest.approx(11000, abs=60) and b2 == pytest.approx(14000, abs=60)


@needs_ffmpeg
def test_a_half_with_no_line_or_no_audio_gets_no_caption(tmp_path):
    d = _data(_scene(line_b=""))
    _sound(h3.narration_path(tmp_path, "scene1_shot1", "b"), lead=0.5, speech=2.0)      # audio, but nothing to show
    assert h3.caption_cues(d, tmp_path, 5.0) == []                                     # half a has a line but no audio


@needs_ffmpeg
def test_a_character_halfs_caption_follows_the_converted_voice(tmp_path):
    d = _data(_scene(kind="speaking", voice="Alex"))
    _sound(h3.voice_path(tmp_path, "scene1_shot1", "a"), lead=1.0, speech=2.5)
    [(a, b, text)] = h3.caption_cues(d, tmp_path, 5.0)
    assert text == "Saving starts small." and a == pytest.approx(1000, abs=60) and b == pytest.approx(3500, abs=60)


@needs_ffmpeg
def test_a_very_short_word_is_shown_for_the_renderers_minimum_and_stays_inside_its_clip(tmp_path):
    d = _data()
    _sound(h3.narration_path(tmp_path, "scene1_shot1", "a"), lead=0.5, speech=0.2)
    [(a, b, _)] = h3.caption_cues(d, tmp_path, 5.0)
    assert b - a == 500 and 0 <= a and b <= 5000
    _sound(h3.narration_path(tmp_path, "scene1_shot1", "b"), lead=4.8, speech=0.2)      # ends right at the clip's end
    cue = h3.caption_cues(d, tmp_path, 5.0)[-1]
    assert cue[1] <= 10000 and cue[1] - cue[0] == 500


# ------------------------------------------------------------------ assemble
def _rendered(tmp_path, d):
    for sc in d["scenes"]:
        for phase, _, _ in h3.scene_halves(sc):
            _clip(h3.clip_path(tmp_path, sc["id"], phase))


def test_preview_says_subtitles_come_afterwards_and_writes_nothing(tmp_path, capsys):
    d = _data()
    for sc in d["scenes"]:
        for phase, _, _ in h3.scene_halves(sc):
            h3.clip_path(tmp_path, sc["id"], phase).parent.mkdir(parents=True, exist_ok=True)
            h3.clip_path(tmp_path, sc["id"], phase).write_bytes(b"x")
    h3.assemble_video(_args(), d, tmp_path)
    out = capsys.readouterr().out
    assert "video_no_subtitles.mp4" in out and "Subtitles (boxed) are burned in afterwards" in out
    assert not (tmp_path / "final").exists()


def test_an_unknown_subtitle_method_is_refused(tmp_path):
    with pytest.raises(ValueError, match="--subtitles"):
        h3.assemble_video(_args(subtitles="fancy"), _data(), tmp_path)


@needs_ffmpeg
def test_assemble_burns_the_captions_and_keeps_the_video_without_them(tmp_path, capsys):
    d = _data()
    _rendered(tmp_path, d)
    _sound(h3.narration_path(tmp_path, "scene1_shot1", "a"), lead=0.5, speech=2.0)
    _sound(h3.narration_path(tmp_path, "scene1_shot1", "b"), lead=0.5, speech=2.0)
    h3.assemble_video(_args(execute=True), d, tmp_path)
    final = tmp_path / "final"
    srt = (final / "subs.srt").read_text(encoding="utf-8")
    assert "00:00:00,500 --> 00:00:02,500\nSaving starts small." in srt
    assert "00:00:05,500 --> 00:00:07,500\nThen it grows." in srt
    assert (final / "video.mp4").is_file() and (final / "video_no_subtitles.mp4").is_file()
    assert (final / "video.mp4").read_bytes() != (final / "video_no_subtitles.mp4").read_bytes()
    assert not list(final.glob("_sub_*.png")) and not (final / "merged_subs.mp4").exists()


@needs_ffmpeg
def test_the_caption_is_actually_drawn_while_it_shows(tmp_path):
    d = _data()
    _rendered(tmp_path, d)
    _sound(h3.narration_path(tmp_path, "scene1_shot1", "a"), lead=0.5, speech=2.0)
    h3.assemble_video(_args(execute=True), d, tmp_path)

    def bottom_brightness(t):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(tmp_path / "final" / "video.mp4"), "-frames:v", "1",
                              "-vf", "crop=iw:ih*0.2:0:ih*0.8,scale=1:1,format=gray", "-f", "rawvideo", "-"],
                             capture_output=True, check=True).stdout
        return raw[0]
    assert bottom_brightness(1.5) != bottom_brightness(4.0)        # the box and the words are on screen at 1.5 s, gone at 4 s


@needs_ffmpeg
def test_subtitles_none_leaves_the_video_as_before(tmp_path):
    d = _data()
    _rendered(tmp_path, d)
    _sound(h3.narration_path(tmp_path, "scene1_shot1", "a"), lead=0.5, speech=2.0)
    h3.assemble_video(_args(execute=True, subtitles="none"), d, tmp_path)
    assert (tmp_path / "final" / "video.mp4").is_file()
    assert not (tmp_path / "final" / "subs.srt").exists() and not (tmp_path / "final" / "video_no_subtitles.mp4").exists()


@needs_ffmpeg
def test_with_nothing_spoken_the_video_is_assembled_without_subtitles(tmp_path, capsys):
    d = _data()
    _rendered(tmp_path, d)
    h3.assemble_video(_args(execute=True), d, tmp_path)
    assert "No spoken lines with audio to caption" in capsys.readouterr().out
    assert (tmp_path / "final" / "video.mp4").is_file() and not (tmp_path / "final" / "subs.srt").exists()


# ------------------------------------------------------------------ the API
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(frame_slice, "FS_ROOT", tmp_path)
    import main
    return TestClient(main.app)


def _project(client):
    m = json.loads(frame_slice.EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    return client.post("/frame-slice/projects", json=m).json()["project_id"]


def test_the_api_passes_the_subtitle_method_on_and_refuses_an_unknown_one(client, monkeypatch):
    seen = []
    monkeypatch.setattr(frame_slice, "_run_stage", lambda pid, d, stage, args: seen.append(args) or {"log": "ok"})
    pid = _project(client)
    assert client.post(f"/frame-slice/projects/{pid}/assemble", data={"subtitles": "none"}).status_code == 200
    assert client.post(f"/frame-slice/projects/{pid}/assemble").status_code == 200
    assert seen[0][seen[0].index("--subtitles") + 1] == "none" and seen[1][seen[1].index("--subtitles") + 1] == "boxed"
    assert client.post(f"/frame-slice/projects/{pid}/assemble", data={"subtitles": "fancy"}).status_code == 400


def test_the_api_passes_the_final_video_size_on_and_refuses_an_unknown_one(client, monkeypatch):
    seen = []
    monkeypatch.setattr(frame_slice, "_run_stage", lambda pid, d, stage, args: seen.append(args) or {"log": "ok"})
    pid = _project(client)
    assert client.post(f"/frame-slice/projects/{pid}/assemble").status_code == 200
    assert client.post(f"/frame-slice/projects/{pid}/assemble", data={"output_resolution": "1080P"}).status_code == 200
    assert seen[0][seen[0].index("--output-resolution") + 1] == "720P"
    assert seen[1][seen[1].index("--output-resolution") + 1] == "1080P"
    assert client.post(f"/frame-slice/projects/{pid}/assemble", data={"output_resolution": "4K"}).status_code == 400


@needs_ffmpeg
def test_the_final_video_has_the_size_that_was_asked_for(tmp_path):
    d = _data()
    _rendered(tmp_path, d)
    h3.assemble_video(_args(execute=True, subtitles="none", output_resolution="1080P"), d, tmp_path)
    size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                           "-of", "csv=p=0", str(tmp_path / "final" / "video.mp4")], capture_output=True, text=True, check=True).stdout
    assert size.strip() == "1920,1080"


@needs_ffmpeg
def test_clips_rendered_at_different_resolutions_still_join(tmp_path):
    """768P and 1080P clips have different shapes (1344x768, 1920x1056): scaled to one size they keep different
    pixel aspect ratios, which concat refuses, so every clip is given a square pixel."""
    d = _data()
    sizes = iter(["1344x768", "1920x1056"])
    for sc in d["scenes"]:
        for phase, _, _ in h3.scene_halves(sc):
            path = h3.clip_path(tmp_path, sc["id"], phase)
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                            f"color=c=0x335577:size={next(sizes)}:rate=24:duration=5", "-f", "webm", str(path)], check=True)
    h3.assemble_video(_args(execute=True, subtitles="none", output_resolution="1080P"), d, tmp_path)
    size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,sample_aspect_ratio",
                           "-of", "csv=p=0", str(tmp_path / "final" / "video.mp4")], capture_output=True, text=True, check=True).stdout
    assert size.strip() == "1920,1080,1:1"

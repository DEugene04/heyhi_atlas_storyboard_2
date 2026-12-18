"""
Sound effects in the frame slice pipeline, without a GPU, a key or the network: the sfx stage with a fake vision model
and a fake sound model (the clips are real, tiny ffmpeg videos), what is trusted of the vision model's answer, the
effects' place in assemble's audio graph (checked on real ffmpeg audio), the Stable Audio Open client around its worker
process, the vision client, and the API.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import frame_slice
from app.clients import sfx_clip_client as designer
from app.clients import sfx_motion as motion
from app.clients import sfx_stable_audio_client as sfx_client
from app.utils import ffmpeg_utils as ff
from bench import h3_three_frame_pipeline as h3

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _scene(**kw):
    scene = {"id": "scene1_shot1", "kind": "action", "voice": "narrator", "start": "s", "middle": "m", "end": "e",
             "motion_a": "A coin drops into a jar.", "motion_b": "The jar fills up.",
             "line_a": "Saving starts small.", "line_b": "Then it grows."}
    return {**scene, **kw}


def _data(**kw):
    return {"style": "photoreal", "look": "realistic", "scenes": [_scene()], **kw}


def _vargs(**kw):
    return Namespace(**{**dict(execute=True, clip_seconds=5.0, seed=900, sfx_steps=50, sfx_provider="stable_audio"), **kw})


def _wav(path: Path, seconds: float, frequency=900, channels=2, rate=44100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency={frequency}:duration={seconds}",
                    "-ac", str(channels), "-ar", str(rate), str(path)], check=True)
    return path


def _clip(path: Path, seconds: float = 5.0, appears=()) -> Path:
    """A real, tiny video: a black picture where a white block appears at each time in `appears` (a movement for the
    detector to find); with none the picture never changes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = "".join(f",drawbox=x={20 + 70 * n}:y=50:w=60:h=60:color=white:t=fill:enable='gte(t,{at})'" for n, at in enumerate(appears))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=black:size=320x180:rate=24:duration={seconds}",
                    "-vf", "format=yuv420p" + blocks, "-f", "webm", str(path)], check=True)
    return path


def _rendered(tmp_path, scene="scene1_shot1", a=(), b=()):
    """Both halves of a scene rendered; `a` and `b` are the times a block appears in each."""
    for half, appears in (("a", a), ("b", b)):
        _clip(h3.clip_path(tmp_path, scene, half), appears=appears)


def _ev(start, length=0.5, strength=0.05):
    """A measured movement, as sfx_motion finds it."""
    return {"start": start, "end": round(start + length, 2), "strength": strength, "box": [0.0, 0.0, 1.0, 1.0]}


def _answer(ambience="", *moves):
    """What the vision model says; moves are (movement number, sound, confidence)."""
    return {"ambience": ambience, "movements": [{"movement": n, "see": "something moves", "sound": s, "confidence": c} for n, s, c in moves]}


COIN = "a single coin dropping into a glass jar"
SILENT = _answer()


class FakeWatcher:
    """Stands in for the vision model: answers in turn and remembers what it was shown."""

    def __init__(self, *answers):
        self.answers, self.seen = list(answers), []

    def watch(self, overview, events, look, kind, context, seconds):
        self.seen.append({"overview": [t for t, _ in overview], "events": [{k: e[k] for k in ("start", "end")} for e in events],
                          "labels": [[label for label, _ in e["frames"]] for e in events], "look": look, "kind": kind,
                          "context": context, "seconds": seconds})
        return self.answers.pop(0)


class FakeSfx:
    """Stands in for Stable Audio Open: writes a tone of the asked length (a little long, like a real take)."""

    def __init__(self, extra=0.4, silent=False):
        self.calls, self.extra, self.silent = [], extra, silent

    def generate(self, jobs):
        self.calls.append(jobs)
        for _, out, _, seconds in jobs:
            if self.silent:
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-t",
                                f"{seconds}", str(out)], check=True)
            else:
                _wav(out, seconds + self.extra)


def _onset(path: Path) -> float:
    """Where the sound in a finished effects file starts, by listening."""
    mono = path.with_suffix(".mono.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", str(mono)], check=True)
    return h3.sound_start(mono)


# ------------------------------------------------------------------ what is trusted of the vision model
def _trusted(look="realistic", ambience="", moves=(), events=(), seconds=5.0):
    return designer.keep_trusted(_answer(ambience, *moves), look, list(events), seconds, h3.SFX_MIN_ROOM, h3.SFX_MIN_GAP)


def test_a_confident_sound_is_placed_at_its_measured_movement_in_time_order():
    got = _trusted(ambience="a quiet office hum", events=[_ev(1.25), _ev(3.0)],
                   moves=[(2, "a heavy wooden door closing", "medium"), (1, COIN, "high")])
    assert got["ambience"] == "a quiet office hum" and got["dropped"] == []
    assert [(e["at"], e["sound"]) for e in got["effects"]] == [(1.25, COIN), (3.0, "a heavy wooden door closing")]


def test_a_time_never_comes_from_the_model():
    answer = _answer("", (1, COIN, "high"))
    answer["movements"][0]["time"] = 4.0                                   # a stray time of its own is ignored
    got = designer.keep_trusted(answer, "realistic", [_ev(1.25)], 5.0, h3.SFX_MIN_ROOM, h3.SFX_MIN_GAP)
    assert [e["at"] for e in got["effects"]] == [1.25]


def test_a_sound_that_cannot_be_trusted_is_dropped_with_its_reason():
    events = [_ev(t) for t in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.7)]
    got = _trusted(events=events, moves=[(1, "soft background music with a coin", "high"), (2, "pop", "high"),
                                         (3, COIN, "low"), (4, "a springy boing as it lands", "high"), (5, "", "high"),
                                         (7, COIN, "high")])                    # 6 is not answered
    assert got["effects"] == []
    reasons = " | ".join(got["dropped"])
    for expect in ("music", "needs 3 to 18", "low confidence", "cartoon", "no sound for it", "did not answer",
                   "too close to the end"):
        assert expect in reasons
    assert len(got["dropped"]) == 7


def test_a_movement_that_starts_before_the_earliest_time_gets_its_sound_placed_there():
    got = _trusted(events=[_ev(0.08)], moves=[(1, COIN, "high")])
    assert got["dropped"] == [] and [e["at"] for e in got["effects"]] == [designer.EARLIEST_AT]


def test_the_same_cartoon_sound_is_fine_in_a_cartoon_and_slides_get_no_ambience():
    assert _trusted(look="illustrated", events=[_ev(2.0)], moves=[(1, "a springy boing as the jar lands", "high")])["effects"]
    got = _trusted(look="slides", ambience="a quiet room tone", events=[_ev(2.0)], moves=[(1, "a soft airy sweep across", "high")])
    assert got["ambience"] == "" and got["effects"] and "none in a presentation" in got["dropped"][0]


def test_two_sounds_on_one_movement_and_too_many_in_a_clip_are_thinned():
    got = _trusted(events=[_ev(1.0), _ev(1.2)], moves=[(1, COIN, "high"), (2, "a coin landing on a table", "high")])
    assert len(got["effects"]) == 1 and "too close" in got["dropped"][0]
    count = designer.MAX_EFFECTS + 1
    many = _trusted(events=[_ev(0.5 + 0.6 * n, 0.2) for n in range(count)],
                    moves=[(n + 1, f"a short sound number {n} of wood", "high") for n in range(count)])
    assert len(many["effects"]) == designer.MAX_EFFECTS and "more than" in many["dropped"][0]


def test_a_sound_is_as_long_as_its_movement_with_a_short_tail():
    assert designer.sound_length(_ev(1.0, 0.5)) == 0.75
    assert designer.sound_length(_ev(1.0, 0.05)) == designer.SOUND_SHORTEST        # never shorter than a blip
    assert designer.sound_length(_ev(1.0, 4.0)) == designer.SOUND_LONGEST          # never longer than the model makes
    assert _trusted(events=[_ev(1.0, 0.5)], moves=[(1, COIN, "high")])["effects"][0]["length"] == 0.75


def test_the_prompt_is_written_for_the_look_and_the_kind_of_shot():
    cartoon, real = designer.system_prompt("illustrated", "action"), designer.system_prompt("realistic", "speaking")
    slides = designer.system_prompt("slides", "speaking")
    assert "cartoon sound design" in cartoon and "Never cartoon sounds" not in cartoon
    assert "Never cartoon sounds" in real and "cartoon sound design" not in real
    assert "talking on screen" in real and "you never give a time" in real and "[[" not in cartoon
    assert "never the presenter" in slides
    assert "stays small" in slides and "strokes sound different from each other" in slides      # a drawn mark is sounded, quietly and per stroke
    assert "fading out gets nothing" in slides and "No scribbling" in slides
    assert "soft click" not in slides and "Do not fall back on a generic click" in slides      # no first example to copy


# ------------------------------------------------------------------ the sound of the start
@needs_ffmpeg
def test_the_start_of_a_sound_is_found_by_listening(tmp_path):
    lead = tmp_path / "lead.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=800:duration=1", "-af", "adelay=700|700",
                    "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", str(lead)], check=True)
    assert 0.65 < h3.sound_start(lead) < 0.75
    silent = tmp_path / "silent.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=22050:cl=mono", "-t", "1", "-c:a", "pcm_s16le",
                    str(silent)], check=True)
    assert h3.sound_start(silent) is None


# ------------------------------------------------------------------ finding the movements
def _frames_with(*moves, count=60):
    """Grey frames at 12 fps: each (frame, y0, y1, x0, x1) turns a block white from that frame on."""
    import numpy as np
    frames = np.zeros((count, motion.HEIGHT, motion.WIDTH), np.uint8)
    for frame, y0, y1, x0, x1 in moves:
        frames[frame:, y0:y1, x0:x1] = 255
    return frames


def test_a_movement_starts_at_the_frame_where_its_change_shows():
    got = motion.events_from_frames(_frames_with((36, 20, 60, 30, 90)))
    assert len(got) == 1 and got[0]["start"] == 3.0 and got[0]["strength"] > 0.1
    assert got[0]["box"][0] < 0.35 and got[0]["box"][2] > 0.55                     # the box is around the block


def test_separate_movements_are_separate_and_a_pause_inside_one_does_not_split_it():
    got = motion.events_from_frames(_frames_with((12, 10, 30, 10, 40), (40, 50, 80, 100, 150)))
    assert [e["start"] for e in got] == [1.0, 3.33]
    import numpy as np
    fade = _frames_with((12, 10, 30, 10, 40), (14, 10, 30, 10, 40))                # a change, a beat of stillness, another
    fade[12:14] = 128
    assert len(motion.events_from_frames(fade)) == 1


def test_a_lip_sized_flicker_is_not_a_movement_and_the_strongest_few_are_kept():
    import numpy as np
    still = np.zeros((60, motion.HEIGHT, motion.WIDTH), np.uint8)
    still[::2, 40:42, 70:80] = 255                                                  # a few pixels flickering every frame
    assert motion.events_from_frames(still) == []
    many = motion.events_from_frames(_frames_with(*[(6 + 7 * n, 5, 10 + 6 * n, 5, 10 + 18 * n) for n in range(8)], count=70))
    assert len(many) == motion.MAX_EVENTS and [e["start"] for e in many] == sorted(e["start"] for e in many)


@needs_ffmpeg
def test_a_real_clip_gives_the_time_a_block_appears_and_close_up_frames(tmp_path):
    clip = _clip(tmp_path / "c.webm", appears=(3.0,))
    got = motion.find_events(clip, 5.0)
    assert len(got) == 1 and abs(got[0]["start"] - 3.0) < 0.2
    assert motion.find_events(_clip(tmp_path / "still.webm"), 5.0) == []
    frames = motion.event_frames(clip, got[0], 5.0, tmp_path, 0)
    assert [label for label, _ in frames][:3] == ["before it starts", "in the middle of it", "after it"] and all(p.is_file() for _, p in frames)
    assert len(motion.overview_frames(clip, 5.0, tmp_path)) == 3


# ------------------------------------------------------------------ the sound of the start
@needs_ffmpeg
def test_the_start_of_a_sound_is_found_by_listening(tmp_path):
    lead = tmp_path / "lead.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=800:duration=1", "-af", "adelay=700|700",
                    "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", str(lead)], check=True)
    assert 0.65 < h3.sound_start(lead) < 0.75
    silent = tmp_path / "silent.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=22050:cl=mono", "-t", "1", "-c:a", "pcm_s16le",
                    str(silent)], check=True)
    assert h3.sound_start(silent) is None


# ------------------------------------------------------------------ the sfx stage
@needs_ffmpeg
def test_the_stage_shows_the_model_each_measured_movement_and_makes_what_it_decided(tmp_path):
    d = _data(scenes=[_scene(kind="speaking", voice="Priya")])
    _rendered(tmp_path, a=(3.0,))
    watcher, fake = FakeWatcher(_answer("a quiet office hum", (1, COIN, "high")), SILENT), FakeSfx(extra=0.0)
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake, watcher)
    first = watcher.seen[0]
    assert len(watcher.seen) == 2 and len(first["overview"]) == 3 and len(first["events"]) == 1
    assert abs(first["events"][0]["start"] - 3.0) < 0.2 and len(first["labels"][0]) == 4 and watcher.seen[1]["events"] == []
    assert first["look"] == "realistic" and first["kind"] == "speaking" and first["seconds"] == 5.0
    assert "photoreal" in first["context"] and "A coin drops into a jar." in first["context"] and "Saving starts small." in first["context"]
    assert [(j[0], j[3]) for j in fake.calls[0]] == [("a quiet office hum", 5.0), (COIN, 2.0)]   # the ambience fills a clip; a one-off is short
    target = h3.sfx_path(tmp_path, "scene1_shot1", "a")
    assert abs(ff.get_duration(target) - 5.0) < 0.1 and abs(_onset(target) - 0.0) < 0.1          # the ambience starts at once
    assert not h3.sfx_path(tmp_path, "scene1_shot1", "b").exists()                               # a silent clip has no file
    plan = h3.sfx_plan(tmp_path, "scene1_shot1", "a")
    assert plan["effects"][0]["sound"] == COIN and plan["events"][0]["start"] == plan["effects"][0]["at"]   # the measurement is kept
    assert h3.sfx_plan(tmp_path, "scene1_shot1", "b") == {"ambience": "", "effects": [], "dropped": [], "events": []}


@needs_ffmpeg
def test_a_one_off_starts_with_its_movement_and_lasts_as_long_as_it(tmp_path):
    d = _data()
    _rendered(tmp_path, a=(3.0,))
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, FakeSfx(extra=0.0), FakeWatcher(_answer("", (1, COIN, "high")), SILENT))
    target = h3.sfx_path(tmp_path, "scene1_shot1", "a")
    assert abs(ff.get_duration(target) - 5.0) < 0.1 and abs(_onset(target) - 3.0) < 0.2
    assert _level(target, 3.0, 0.3) > -40 and _level(target, 3.7, 1.2) < -60       # the 2 s take is cut to the movement's length


@needs_ffmpeg
def test_nothing_trusted_means_a_silent_clip_and_no_sound_model_is_loaded(tmp_path, capsys):
    d = _data()
    _rendered(tmp_path, a=(3.0,), b=(2.0,))
    fake = FakeSfx()
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake,
                 FakeWatcher(_answer("", (1, COIN, "low")), _answer("", (1, "", "high"))))
    out = capsys.readouterr().out
    assert not fake.calls and "low confidence" in out and "no sound for it" in out and "Nothing to generate" in out
    assert not list((tmp_path / "sfx").glob("*.wav"))


@needs_ffmpeg
def test_a_slide_with_no_movement_is_silent_without_asking_the_model(tmp_path, capsys):
    d = _data(look="slides")
    _rendered(tmp_path)
    watcher = FakeWatcher()
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, FakeSfx(), watcher)
    assert not watcher.seen and "no movement on the slide" in capsys.readouterr().out
    _rendered(tmp_path / "moving", a=(2.0,))
    moving = FakeWatcher(_answer("", (1, "a broad airy sweep across the slide", "high")), SILENT)
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path / "moving", FakeSfx(), moving)
    assert [w["look"] for w in moving.seen] == ["slides"]                           # only the clip that moves is asked about


@needs_ffmpeg
def test_the_stage_previews_for_free_and_never_watches_a_clip_twice(tmp_path, capsys):
    d, fake = _data(), FakeSfx(extra=0.0)
    _rendered(tmp_path, b=(3.0,))
    watcher = FakeWatcher(_answer("a quiet office hum"), _answer("", (1, COIN, "high")))
    h3.sfx_clips(_vargs(execute=False), d, d["scenes"], tmp_path, fake, watcher)
    assert not fake.calls and not watcher.seen and "will be watched" in capsys.readouterr().out
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake, watcher)
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake, FakeWatcher())                # nothing left to ask, nothing left to make
    assert len(watcher.seen) == 2 and len(fake.calls) == 1 and "Nothing to generate" in capsys.readouterr().out


@needs_ffmpeg
def test_a_watched_clip_whose_effects_were_not_made_yet_is_made_without_watching_again(tmp_path):
    d = _data()
    _rendered(tmp_path)

    class Broken(FakeSfx):
        def generate(self, jobs):
            raise sfx_client.SfxError("no GPU")
    with pytest.raises(sfx_client.SfxError):
        h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, Broken(), FakeWatcher(_answer("a quiet office hum"), SILENT))
    fake = FakeSfx()
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake, FakeWatcher())                # no answers left: it must not ask
    assert h3.sfx_path(tmp_path, "scene1_shot1", "a").is_file() and len(fake.calls) == 1


@needs_ffmpeg
def test_a_damaged_plan_is_watched_again(tmp_path):
    d = _data()
    _rendered(tmp_path)
    plan = h3.sfx_plan_path(tmp_path, "scene1_shot1", "a")
    plan.parent.mkdir(parents=True)
    plan.write_text("{not json")
    assert h3.sfx_plan(tmp_path, "scene1_shot1", "a") is None
    watcher = FakeWatcher(SILENT, SILENT)
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, FakeSfx(), watcher)
    assert len(watcher.seen) == 2 and h3.sfx_plan(tmp_path, "scene1_shot1", "a")["effects"] == []


def test_a_missing_clip_is_an_error_before_any_paid_call(tmp_path):
    d = _data()
    _clip(h3.clip_path(tmp_path, "scene1_shot1", "a"))                                      # b is not rendered
    watcher = FakeWatcher(SILENT, SILENT)
    with pytest.raises(FileNotFoundError, match="Render the clip first"):
        h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, FakeSfx(), watcher)
    assert not watcher.seen


@needs_ffmpeg
def test_a_short_take_is_padded_and_the_mix_fades_so_a_clip_edge_never_clicks(tmp_path):
    d = _data()
    _rendered(tmp_path)
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, FakeSfx(extra=-2.0), FakeWatcher(_answer("rain on a tin roof"), SILENT))   # 3 s of rain
    target = h3.sfx_path(tmp_path, "scene1_shot1", "a")
    assert abs(ff.get_duration(target) - 5.0) < 0.1
    tail = subprocess.run(["ffmpeg", "-hide_banner", "-ss", "4.8", "-i", str(target), "-af", "volumedetect", "-f", "null", "-"],
                          capture_output=True, text=True).stderr
    assert float(re.search(r"max_volume: (-?[\d.]+) dB", tail).group(1)) < -60


@needs_ffmpeg
def test_a_sound_the_model_made_silent_is_left_out(tmp_path, capsys):
    d = _data()
    _rendered(tmp_path, a=(3.0,))
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, FakeSfx(silent=True), FakeWatcher(_answer("", (1, COIN, "high")), SILENT))
    assert "made silence" in capsys.readouterr().out and not h3.sfx_path(tmp_path, "scene1_shot1", "a").exists()


# ------------------------------------------------------------------ assemble's audio graph
def _assemble(tmp_path, capsys, data, voices=(), effects=(), **kw):
    for sc in data["scenes"]:
        for phase, _, _ in h3.scene_halves(sc):
            h3.clip_path(tmp_path, sc["id"], phase).parent.mkdir(parents=True, exist_ok=True)
            h3.clip_path(tmp_path, sc["id"], phase).write_bytes(b"x")
    for sid, phase in voices:
        h3.voice_path(tmp_path, sid, phase).parent.mkdir(parents=True, exist_ok=True)
        h3.voice_path(tmp_path, sid, phase).write_bytes(b"w")
    for sid, phase in effects:
        h3.sfx_path(tmp_path, sid, phase).parent.mkdir(parents=True, exist_ok=True)
        h3.sfx_path(tmp_path, sid, phase).write_bytes(b"w")
    args = Namespace(**{**dict(execute=False, seconds=5.0, clip_seconds=5.0, voice=None, music=None, music_volume=0.1,
                               sfx_volume=0.35, subtitles="none", output_resolution="720P"), **kw})
    h3.assemble_video(args, data, tmp_path)
    return capsys.readouterr().out


def test_assemble_places_each_effect_at_its_clips_start(tmp_path, capsys):
    d = _data(scenes=[_scene(), _scene(id="scene1_shot2")])
    out = _assemble(tmp_path, capsys, d, effects=[("scene1_shot1", "a"), ("scene1_shot2", "b")])
    assert "adelay=0|0[sx0]" in out and "adelay=15000|15000[sx3]" in out and "[sx1]" not in out   # clip index 3 = 15 s
    assert "volume=0.35[sfx]" in out and "-map [aout]" in out.replace("'", "").replace('"', "")


def test_effects_are_ducked_under_speech_and_left_alone_when_nobody_speaks(tmp_path, capsys):
    d = _data(scenes=[_scene(kind="speaking", voice="Alex")])
    with_speech = _assemble(tmp_path, capsys, d, voices=[("scene1_shot1", "a")], effects=[("scene1_shot1", "a")])
    assert "sidechaincompress" in with_speech and "apad[speech_key_held]" in with_speech
    without = _assemble(tmp_path / "no_voice", capsys, d, effects=[("scene1_shot1", "a")])
    assert "sidechaincompress" not in without and "[sfx]apad[aout]" in without


def test_a_preview_works_when_a_final_video_exists_but_executing_still_refuses_to_overwrite(tmp_path, capsys):
    d = _data()
    final = tmp_path / "final" / "video.mp4"
    final.parent.mkdir(parents=True)
    final.write_bytes(b"old")
    out = _assemble(tmp_path, capsys, d, effects=[("scene1_shot1", "a")], sfx_volume=0.15)
    assert "volume=0.15[sfx]" in out or "volume=0.15" in out                   # the preview shows the volume that was asked for
    with pytest.raises(FileExistsError, match="Output exists"):
        _assemble(tmp_path, capsys, d, execute=True)
    assert final.read_bytes() == b"old"


def test_a_project_without_effects_is_assembled_exactly_as_before(tmp_path, capsys):
    out = _assemble(tmp_path, capsys, _data(scenes=[_scene(kind="speaking", voice="Alex")]), voices=[("scene1_shot1", "a")])
    assert "adelay=0|0" in out and "sfx" not in out and "sidechaincompress" not in out


def test_music_may_ride_on_effects_alone_and_the_volume_is_checked(tmp_path, capsys):
    music = tmp_path / "m.wav"
    music.write_bytes(b"m")
    out = _assemble(tmp_path / "with_effects", capsys, _data(), effects=[("scene1_shot1", "a")], music=music)
    assert "[music]" in out
    with pytest.raises(ValueError, match="Music requires"):
        _assemble(tmp_path / "nothing", capsys, _data(), music=music)
    with pytest.raises(ValueError, match="sfx-volume"):
        _assemble(tmp_path / "loud", capsys, _data(), effects=[("scene1_shot1", "a")], sfx_volume=1.5)


def _level(path: Path, start: float, length: float) -> float:
    stderr = subprocess.run(["ffmpeg", "-hide_banner", "-ss", str(start), "-t", str(length), "-i", str(path), "-vn",
                             "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True).stderr
    return float(re.search(r"mean_volume: (-?[\d.]+) dB", stderr).group(1))


@needs_ffmpeg
def test_real_audio_effects_duck_under_speech_and_still_play_after_the_last_voice(tmp_path):
    """Two clips; the character speaks for 2 s of the first, an effect plays under each. A compressor that stops with
    its speech would silence the second effect (it did, before the speech key was padded)."""
    d = _data(scenes=[_scene(kind="speaking", voice="Alex")])
    for phase in "ab":
        clip = h3.clip_path(tmp_path, "scene1_shot1", phase)
        clip.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=64x64:d=5:r=24", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-f", "mp4", str(clip)], check=True)
        _wav(h3.sfx_path(tmp_path, "scene1_shot1", phase), 5.0)
    voice = h3.voice_path(tmp_path, "scene1_shot1", "a")
    voice.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=2", "-af", "apad",
                    "-t", "5", "-ac", "1", "-ar", "24000", str(voice)], check=True)
    h3.assemble_video(Namespace(execute=True, seconds=5.0, clip_seconds=5.0, voice=None, music=None, music_volume=0.1,
                                sfx_volume=0.35, subtitles="none", output_resolution="720P"), d, tmp_path)
    final = tmp_path / "final" / "video.mp4"
    effect_alone = _level(h3.sfx_path(tmp_path, "scene1_shot1", "a"), 0, 5) + 20 * __import__("math").log10(0.35)
    assert abs(_level(final, 2.6, 1.9) - effect_alone) < 1.0          # after the speech: the effect at its set level
    assert abs(_level(final, 5.5, 4.0) - effect_alone) < 1.0          # second half, no voice there: still heard
    assert _level(final, 0.5, 1.0) < effect_alone + 1.0 + 9           # speech is loud; the effect adds almost nothing


# ------------------------------------------------------------------ the model client
def _installed(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "sao"
    (folder / "transformer").mkdir(parents=True)
    (folder / "model_index.json").write_text("{}")
    (folder / "transformer" / "diffusion_pytorch_model.safetensors").write_bytes(b"w")
    monkeypatch.setenv("STABLE_AUDIO_OPEN_DIR", str(folder))
    return folder


def test_a_model_folder_this_user_cannot_enter_is_not_ready_rather_than_a_crash(tmp_path, monkeypatch):
    _installed(tmp_path, monkeypatch)
    assert sfx_client.model_ready()
    monkeypatch.setattr(sfx_client.os, "access", lambda *a, **k: False)
    assert not sfx_client.model_ready()


def test_the_client_refuses_to_start_without_the_model(tmp_path, monkeypatch):
    monkeypatch.setenv("STABLE_AUDIO_OPEN_DIR", str(tmp_path / "missing"))
    assert not sfx_client.model_ready()
    with pytest.raises(sfx_client.SfxError, match="not installed"):
        sfx_client.StableAudioSfxClient()


def test_the_client_sends_one_request_for_the_whole_batch_to_the_worker(tmp_path, monkeypatch):
    folder = _installed(tmp_path, monkeypatch)
    monkeypatch.setenv("STABLE_AUDIO_OPEN_PYTHON", "/venv/bin/python")
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["request"] = cmd, json.loads(Path(cmd[2]).read_text())
        for job in seen["request"]["jobs"]:
            Path(job["out"]).write_bytes(b"w")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(sfx_client.subprocess, "run", fake_run)
    out_a, out_b = tmp_path / "a.wav", tmp_path / "b.wav"
    sfx_client.StableAudioSfxClient().generate([("a pop", out_a, 1, 5.0), ("a click", out_b, 2, 2.0)])
    request = seen["request"]
    assert seen["cmd"][0] == "/venv/bin/python" and seen["cmd"][1] == str(sfx_client.WORKER)
    assert request["model"] == str(folder) and request["steps"] == 50
    assert [j["prompt"] for j in request["jobs"]] == ["a pop", "a click"] and "music" in request["negative"]
    assert [j["seconds"] for j in request["jobs"]] == [5.0, 2.0]                      # each effect has its own length


def test_a_failed_or_silent_worker_is_an_error_with_its_words(tmp_path, monkeypatch):
    _installed(tmp_path, monkeypatch)
    client = sfx_client.StableAudioSfxClient()
    monkeypatch.setattr(sfx_client.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 2, "", "no CUDA GPU is visible"))
    with pytest.raises(sfx_client.SfxError, match="no CUDA GPU"):
        client.generate([("a pop", tmp_path / "a.wav", 1, 5.0)])
    monkeypatch.setattr(sfx_client.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    with pytest.raises(sfx_client.SfxError, match="without writing"):
        client.generate([("a pop", tmp_path / "a.wav", 1, 5.0)])
    with pytest.raises(sfx_client.SfxError, match="at most"):
        client.generate([("a pop", tmp_path / "a.wav", 1, 60.0)])


# ------------------------------------------------------------------ the API
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(frame_slice, "FS_ROOT", tmp_path)
    import main
    return TestClient(main.app)


def _project(client):
    m = json.loads(frame_slice.EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    r = client.post("/frame-slice/projects", json=m)
    assert r.status_code == 200, r.text
    pid = r.json()["project_id"]
    return pid, client.get(f"/frame-slice/projects/{pid}").json()["manifest"]["scenes"][0]["id"]


def _fake_render(d: Path, sid: str):
    for rel in (f"clips/{sid}_a.webm", f"clips/{sid}_b.webm"):
        (d / rel).parent.mkdir(exist_ok=True)
        (d / rel).write_bytes(b"x")


def _plan(d: Path, sid: str, half: str, **plan):
    path = h3.sfx_plan_path(d, sid, half)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"ambience": "", "effects": [], "dropped": [], **plan}))


def test_status_has_nothing_to_watch_until_clips_are_rendered_then_shows_what_was_decided(client):
    pid, sid = _project(client)
    d = frame_slice._project_dir(pid)
    st = client.get(f"/frame-slice/projects/{pid}").json()["status"]
    assert st["sfx_total"] == 0 and st["scenes"][0]["sfx"] == {}
    _fake_render(d, sid)
    st = client.get(f"/frame-slice/projects/{pid}").json()["status"]
    assert st["scenes"][0]["sfx"] == {"a": None, "b": None} and st["sfx_total"] >= 2 and st["sfx_watched"] == 0
    _plan(d, sid, "a", ambience="a quiet office hum", effects=[{"at": 3.0, "sound": COIN}], dropped=["x: low confidence"])
    _plan(d, sid, "b")
    st = client.get(f"/frame-slice/projects/{pid}").json()["status"]
    a = st["scenes"][0]["sfx"]["a"]
    assert a["effects"] == [{"at": 3.0, "sound": COIN}] and a["ambience"] == "a quiet office hum" and a["made"] is False
    assert st["sfx_watched"] == 2 and st["sfx_sounds"] == 2 and st["scenes"][0]["sfx"]["b"]["effects"] == []


def test_sfx_preview_is_free_and_says_what_will_be_watched(client):
    pid, sid = _project(client)
    _fake_render(frame_slice._project_dir(pid), sid)
    r = client.post(f"/frame-slice/projects/{pid}/sfx", json={})
    assert r.status_code == 200, r.text
    assert "Sound effect plan" in r.json()["log"] and "will be watched" in r.json()["log"] and "Preview only" in r.json()["log"]


def test_sfx_execute_needs_the_sound_model_and_the_openai_key_to_watch(client, monkeypatch):
    pid, sid = _project(client)
    d = frame_slice._project_dir(pid)
    _fake_render(d, sid)
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: {"ffmpeg": True})
    monkeypatch.setattr(frame_slice, "_run_stage", lambda *a, **k: {"log": "ok"})
    monkeypatch.setattr(frame_slice.sfx_stable_audio_client, "model_ready", lambda: False)
    r = client.post(f"/frame-slice/projects/{pid}/sfx", json={"execute": True, "scene": [sid]})
    assert r.status_code == 503 and "Stable Audio Open" in r.json()["detail"]
    monkeypatch.setattr(frame_slice.sfx_stable_audio_client, "model_ready", lambda: True)
    monkeypatch.setattr(frame_slice, "_openai_key_configured", lambda: False)
    r = client.post(f"/frame-slice/projects/{pid}/sfx", json={"execute": True, "scene": [sid]})
    assert r.status_code == 503 and "OpenAI" in r.json()["detail"]
    _plan(d, sid, "a")
    _plan(d, sid, "b")                                                       # everything is already watched: no key needed
    assert client.post(f"/frame-slice/projects/{pid}/sfx", json={"execute": True, "scene": [sid]}).status_code == 200


def test_replace_decides_and_makes_the_effects_again_and_touches_nothing_else(client, monkeypatch):
    pid, sid = _project(client)
    d = frame_slice._project_dir(pid)
    _fake_render(d, sid)
    _plan(d, sid, "a", ambience="a quiet office hum")
    for rel in (f"sfx/{sid}_a.wav", f"sfx/{sid}_b.wav", f"voice/{sid}_a.wav"):
        (d / rel).parent.mkdir(exist_ok=True)
        (d / rel).write_bytes(b"x")
    monkeypatch.setattr(frame_slice.sfx_stable_audio_client, "model_ready", lambda: True)
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: {"ffmpeg": True})
    monkeypatch.setattr(frame_slice, "_run_stage", lambda *a, **k: {"log": "ok"})
    monkeypatch.setattr(frame_slice, "_openai_key_configured", lambda: True)
    client.post(f"/frame-slice/projects/{pid}/sfx", json={"execute": True, "scene": [sid]})
    assert (d / f"sfx/{sid}_a.wav").exists() and h3.sfx_plan_path(d, sid, "a").exists()    # kept: replace was not asked
    assert client.post(f"/frame-slice/projects/{pid}/sfx", json={"execute": True, "replace": True, "scene": [sid]}).status_code == 200
    assert not (d / f"sfx/{sid}_a.wav").exists() and not (d / f"sfx/{sid}_b.wav").exists() and not h3.sfx_plan_path(d, sid, "a").exists()
    assert (d / f"voice/{sid}_a.wav").exists() and (d / f"clips/{sid}_a.webm").exists()


def test_the_defaults_report_whether_the_sound_model_is_here(client, monkeypatch):
    monkeypatch.setattr(frame_slice.sfx_stable_audio_client, "model_ready", lambda: True)
    assert client.get("/frame-slice/defaults").json()["capabilities"]["sfx_model"] is True


# ------------------------------------------------------------------ the vision client
class _FakeOpenAI:
    answer: dict = {}
    sent: dict = {}

    def __init__(self, **kw):
        self.chat = self
        self.completions = self

    def create(self, **kw):
        type(self).sent = kw
        message = type("M", (), {"content": json.dumps(type(self).answer) if isinstance(type(self).answer, dict) else type(self).answer})()
        return type("R", (), {"choices": [type("C", (), {"message": message})()]})()


def _shown(tmp_path, count=1):
    """Three whole frames and `count` movements with their close-up frames, as the stage hands them over."""
    def png(name):
        f = tmp_path / name
        f.write_bytes(b"png")
        return f
    overview = [(t, png(f"o{n}.png")) for n, t in enumerate((0.1, 2.5, 4.85))]
    events = [{**_ev(3.0 + n), "frames": [(label, png(f"e{n}{i}.png")) for i, label in
                                          enumerate(("before it starts", "in the middle of it", "after it", "the whole picture in the middle of it"))]}
              for n in range(count)]
    return overview, events


def test_the_clip_client_needs_a_key_and_shows_every_movement_with_its_numbers(tmp_path, monkeypatch):
    for name in ("HEYHI_OPENAI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(designer, "REPO_ROOT", tmp_path)                    # no .env here to supply one
    with pytest.raises(designer.ClipError, match="OpenAI API key"):
        designer.OpenAISfxClipClient()
    monkeypatch.setenv("HEYHI_OPENAI_API_KEY", "k")
    import openai
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    _FakeOpenAI.answer = _answer("a quiet office hum", (1, COIN, "high"))
    overview, events = _shown(tmp_path, count=2)
    got = designer.OpenAISfxClipClient().watch(overview, events, "realistic", "action", "Video style: photoreal", 5.0)
    assert got == _FakeOpenAI.answer
    sent = _FakeOpenAI.sent
    content = sent["messages"][1]["content"]
    texts = [c["text"] for c in content if c["type"] == "text"]
    assert "time 2.50 s:" in texts and "Video style: photoreal" in texts[0]
    assert any(t.startswith("Movement 1: starts at 3.00 s, lasts 0.50 s") for t in texts) and any(t.startswith("Movement 2: starts at 4.00 s") for t in texts)
    assert texts.count("before it starts:") == 2 and sum(c["type"] == "image_url" for c in content) == 3 + 2 * 4
    assert "Never cartoon sounds" in sent["messages"][0]["content"] and sent["response_format"]["json_schema"]["strict"] is True
    assert "movements" in sent["response_format"]["json_schema"]["schema"]["required"]


def test_a_clip_with_no_movement_tells_the_model_so(tmp_path, monkeypatch):
    monkeypatch.setenv("HEYHI_OPENAI_API_KEY", "k")
    import openai
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    _FakeOpenAI.answer = SILENT
    designer.OpenAISfxClipClient().watch(_shown(tmp_path, 0)[0], [], "realistic", "action", "x", 5.0)
    assert any("No movement was measured" in c.get("text", "") for c in _FakeOpenAI.sent["messages"][1]["content"])


def test_an_answer_that_is_not_json_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("HEYHI_OPENAI_API_KEY", "k")
    import openai
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    _FakeOpenAI.answer = "not json"
    with pytest.raises(designer.ClipError, match="JSON"):
        designer.OpenAISfxClipClient().watch(*_shown(tmp_path), "realistic", "action", "x", 5.0)


# ---------------------------------------------------------------- ElevenLabs as the sound maker
from app.clients import sfx_elevenlabs_client as eleven_client      # noqa: E402


class _FakeEleven:
    """Stands in for the ElevenLabs SDK: text_to_sound_effects.convert streams mp3 bytes (a real, tiny one)."""
    def __init__(self, mp3: bytes):
        self.calls = []
        self.text_to_sound_effects = self
        self._mp3 = mp3

    def convert(self, **kw):
        self.calls.append(kw)
        return iter([self._mp3[:100], self._mp3[100:]])


@needs_ffmpeg
def test_elevenlabs_client_writes_one_wav_per_job_and_asks_for_the_length(tmp_path):
    mp3 = tmp_path / "tone.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", str(mp3)], check=True)
    client = eleven_client.ElevenLabsSfxClient(api_key="k")
    client._client = fake = _FakeEleven(mp3.read_bytes())
    a, b = tmp_path / "out" / "a.wav", tmp_path / "out" / "b.wav"
    client.generate([("a pop", a, 1, 2.0), ("a click", b, 2, 5.0)])
    assert [c["duration_seconds"] for c in fake.calls] == [2.0, 5.0] and fake.calls[0]["text"] == "a pop"
    rate = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=sample_rate,channels", "-of", "csv=p=0", str(a)],
                          capture_output=True, text=True, check=True).stdout.strip()
    assert rate == "44100,2" and b.is_file()


def test_elevenlabs_client_refuses_a_length_it_cannot_make_and_a_missing_key(tmp_path, monkeypatch):
    monkeypatch.delenv("HEYHI_ELEVENLABS_API_KEY", raising=False)
    with pytest.raises(sfx_client.SfxError, match="not set"):
        eleven_client.ElevenLabsSfxClient()
    client = eleven_client.ElevenLabsSfxClient(api_key="k")
    with pytest.raises(sfx_client.SfxError, match="0.5 to 30"):
        client.generate([("a pop", tmp_path / "a.wav", 1, 0.2)])


def test_the_stage_picks_the_sound_maker_by_provider(monkeypatch):
    made = []
    monkeypatch.setattr(sfx_client, "StableAudioSfxClient", lambda steps: made.append(("stable", steps)) or "S")
    monkeypatch.setattr(eleven_client, "ElevenLabsSfxClient", lambda: made.append(("eleven",)) or "E")
    assert h3.make_sfx_client("stable_audio", 50) == "S" and h3.make_sfx_client("elevenlabs", 50) == "E"
    assert made == [("stable", 50), ("eleven",)]


def test_the_api_passes_the_sound_provider_on_and_needs_its_key(client, monkeypatch):
    seen = []
    monkeypatch.setattr(frame_slice, "_run_stage", lambda pid, d, stage, args: seen.append(args) or {"log": "ok"})
    caps = {"ffmpeg": True, "image_api_key": True, "sfx_model": False}
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: caps)
    monkeypatch.setattr(frame_slice, "_elevenlabs_key_configured", lambda: False)
    pid = client.post("/frame-slice/projects", json=json.loads(frame_slice.EXAMPLE_MANIFEST.read_text(encoding="utf-8"))).json()["project_id"]
    assert client.post(f"/frame-slice/projects/{pid}/sfx", json={"execute": True, "provider": "elevenlabs"}).status_code == 503
    monkeypatch.setattr(frame_slice, "_elevenlabs_key_configured", lambda: True)
    monkeypatch.setattr(frame_slice, "_openai_key_configured", lambda: True)
    assert client.post(f"/frame-slice/projects/{pid}/sfx", json={"execute": True, "provider": "elevenlabs"}).status_code == 200
    assert client.post(f"/frame-slice/projects/{pid}/sfx", json={}).status_code == 200
    assert seen[0][seen[0].index("--sfx-provider") + 1] == "elevenlabs" and seen[1][seen[1].index("--sfx-provider") + 1] == "stable_audio"
    assert client.post(f"/frame-slice/projects/{pid}/sfx", json={"provider": "suno"}).status_code == 422

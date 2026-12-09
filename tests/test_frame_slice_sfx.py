"""
Sound effects in the frame slice pipeline, without a GPU, a key or the network: the scene fields, the sfx stage
with a fake sound model, the effects' place in assemble's audio graph (checked on real ffmpeg audio), the Stable
Audio Open client around its worker process, and the API.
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
from app.clients import sfx_stable_audio_client as sfx_client
from app.utils import ffmpeg_utils as ff
from bench import h3_three_frame_pipeline as h3

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _scene(**kw):
    scene = {"id": "scene1_shot1", "kind": "action", "voice": "narrator", "start": "s", "middle": "m", "end": "e",
             "motion_a": "A coin drops into a jar.", "motion_b": "The jar fills up.",
             "line_a": "Saving starts small.", "line_b": "Then it grows.",
             "sfx_a": "a single coin dropping into a glass jar", "sfx_b": ""}
    return {**scene, **kw}


def _data(**kw):
    return {"style": "photoreal", "look": "realistic", "scenes": [_scene()], **kw}


def _vargs(**kw):
    return Namespace(**{**dict(execute=True, clip_seconds=5.0, seed=900, sfx_steps=50), **kw})


def _wav(path: Path, seconds: float, frequency=900, channels=2, rate=44100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency={frequency}:duration={seconds}",
                    "-ac", str(channels), "-ar", str(rate), str(path)], check=True)
    return path


# ------------------------------------------------------------------ the scene fields
def test_a_scene_may_carry_sfx_text_and_only_text(tmp_path):
    m = json.loads(frame_slice.EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    m["scenes"][0].update({"sfx_a": "a soft click", "sfx_b": ""})
    path = tmp_path / "m.json"
    path.write_text(json.dumps(m))
    assert h3.load_manifest(path)["scenes"][0]["sfx_a"] == "a soft click"
    m["scenes"][0]["sfx_b"] = 3
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="sfx_b"):
        h3.load_manifest(path)


def test_only_halves_with_a_prompt_have_an_effect():
    scene = _scene()
    assert h3.sfx_halves(scene) == ["a"] and h3.sfx_text(scene, "a") == "a single coin dropping into a glass jar"
    assert h3.sfx_halves(_scene(sfx_a="  ", sfx_b="")) == [] and h3.sfx_halves({"id": "x", "shape": "pair", "sfx_a": "a pop"}) == ["a"]
    assert h3.sfx_path(Path("/p"), "scene1_shot1", "a") == Path("/p/sfx/scene1_shot1_a.wav")


# ------------------------------------------------------------------ the sfx stage
class FakeSfx:
    """Stands in for Stable Audio Open: writes a tone of the asked length (a little long, like a real take)."""

    def __init__(self, extra=0.4):
        self.calls, self.extra = [], extra

    def generate(self, jobs):
        self.calls.append(jobs)
        for _, out, _, seconds in jobs:
            _wav(out, seconds + self.extra)


class FakeCue:
    """Stands in for the vision model: answers (time, confidence, note) in turn and remembers what it was asked."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def find_moment(self, frames, moment, sound, seconds):
        self.asked.append((len(frames), moment, sound, seconds))
        return self.answers.pop(0)


def _clip(path: Path, seconds: float = 5.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size=320x180:rate=24",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _moment_scene(**kw):
    return _scene(sfx_a="a single coin dropping into a glass jar", sfx_a_moment="the coin lands in the jar", **kw)


def _onset(path: Path) -> float:
    """Where the sound in a finished effect file starts, by listening."""
    mono = path.with_suffix(".mono.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", str(mono)], check=True)
    return h3.sound_start(mono)


@needs_ffmpeg
def test_each_effect_is_made_from_its_prompt_and_fitted_to_one_clip_slot(tmp_path):
    d = _data(scenes=[_scene(), _scene(id="scene1_shot2", sfx_a="rain on a tin roof", sfx_b="a distant door closing")])
    fake = FakeSfx()
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake)
    jobs = fake.calls[0]
    assert [j[0] for j in jobs] == ["a single coin dropping into a glass jar", "rain on a tin roof", "a distant door closing"]
    assert {j[3] for j in jobs} == {5.0} and len({j[2] for j in jobs}) == 3                     # different seeds: the same words are not the same sound
    for sid, phase in [("scene1_shot1", "a"), ("scene1_shot2", "a"), ("scene1_shot2", "b")]:
        assert abs(ff.get_duration(h3.sfx_path(tmp_path, sid, phase)) - 5.0) < 0.1
    assert not h3.sfx_path(tmp_path, "scene1_shot1", "b").exists()               # no prompt, no effect


@needs_ffmpeg
def test_a_short_take_is_padded_and_the_effect_fades_so_a_slot_edge_never_clicks(tmp_path):
    d = _data()
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, FakeSfx(extra=-2.0))        # the model came back 3 s long
    target = h3.sfx_path(tmp_path, "scene1_shot1", "a")
    assert abs(ff.get_duration(target) - 5.0) < 0.1
    tail = subprocess.run(["ffmpeg", "-hide_banner", "-ss", "4.8", "-i", str(target), "-af", "volumedetect", "-f", "null", "-"],
                          capture_output=True, text=True).stderr
    assert float(re.search(r"max_volume: (-?[\d.]+) dB", tail).group(1)) < -60       # silent at the very end


@needs_ffmpeg
def test_sfx_stage_is_resumable_and_previews_for_free(tmp_path, capsys):
    d, fake = _data(), FakeSfx()
    h3.sfx_clips(_vargs(execute=False), d, d["scenes"], tmp_path, fake)
    assert not fake.calls and "Preview only" in capsys.readouterr().out
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake)
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake)
    assert len(fake.calls) == 1 and "already exist" in capsys.readouterr().out


def test_sfx_stage_with_nothing_written_says_so_and_loads_nothing(tmp_path, capsys):
    d = _data(scenes=[_scene(sfx_a="")])
    fake = FakeSfx()
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake)
    assert not fake.calls and "write them first" in capsys.readouterr().out


# ------------------------------------------------------------------ when a one-off happens
def test_moments_and_given_times_are_checked(tmp_path):
    m = json.loads(frame_slice.EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    m["scenes"][0].update({"sfx_a": "a click", "sfx_a_moment": "the bulb lights up", "sfx_a_at": 2.5})
    path = tmp_path / "m.json"
    path.write_text(json.dumps(m))
    assert h3.load_manifest(path)["scenes"][0]["sfx_a_at"] == 2.5
    for key, bad, match in [("sfx_a_moment", 3, "sfx_a_moment"), ("sfx_a_at", -1, "sfx_a_at"), ("sfx_a_at", "soon", "sfx_a_at"),
                            ("sfx_a_at", 99, "sfx_a_at")]:
        broken = json.loads(json.dumps(m))
        broken["scenes"][0][key] = bad
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError, match=match):
            h3.load_manifest(path)


def test_what_is_known_about_a_moment_without_searching(tmp_path):
    scene = _moment_scene()
    assert h3.sfx_cue(scene, "a", tmp_path) == ("unsearched", None)
    assert h3.sfx_cue({**scene, "sfx_a_at": 2.5}, "a", tmp_path) == ("manual", 2.5)      # a given time needs no search
    cue = h3.sfx_cue_path(tmp_path, scene["id"], "a")
    cue.parent.mkdir(parents=True)
    cue.write_text(json.dumps({"moment": "the coin lands in the jar", "at": 3.1, "why": "x"}))
    assert h3.sfx_cue(scene, "a", tmp_path) == ("found", 3.1)
    assert h3.sfx_cue({**scene, "sfx_a_moment": "the jar tips over"}, "a", tmp_path) == ("unsearched", None)   # reworded: look again
    cue.write_text(json.dumps({"moment": "the coin lands in the jar", "at": None, "why": "x"}))
    assert h3.sfx_cue(scene, "a", tmp_path) == ("none", None)
    cue.write_text("not json")
    assert h3.sfx_cue(scene, "a", tmp_path) == ("unsearched", None)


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


@needs_ffmpeg
def test_a_time_is_taken_only_when_both_looks_find_it_with_confidence_and_agree(tmp_path):
    clip = _clip(tmp_path / "c.webm")
    at, why = h3.find_sfx_time(FakeCue((3.0, "high", "ok"), (3.1, "medium", "ok")), clip, "the coin lands", "a coin", 5.0)
    assert at == 3.05 and "agree" in why
    for answers, expect in [([(3.0, "high", ""), (4.0, "high", "")], "disagree"),
                            ([(3.0, "low", "blurry"), (3.0, "high", "")], "blurry"),
                            ([(3.0, "high", ""), (None, "high", "never appears")], "never appears")]:
        at, why = h3.find_sfx_time(FakeCue(*answers), clip, "the coin lands", "a coin", 5.0)
        assert at is None and expect in why
    cue = FakeCue((3.0, "high", ""), (3.0, "high", ""))
    h3.find_sfx_time(cue, clip, "m", "s", 5.0)
    assert [a[0] for a in cue.asked] == [20, 19] and cue.asked[0][1:] == ("m", "s", 5.0)   # 4 fps over 5 s; the second look is 0.125 s in


@needs_ffmpeg
def test_a_one_off_is_made_short_and_starts_where_its_moment_happens(tmp_path):
    d = _data(scenes=[_moment_scene()])
    _clip(h3.clip_path(tmp_path, "scene1_shot1", "a"))
    fake, cue = FakeSfx(extra=0.0), FakeCue((3.0, "high", "ok"), (3.0, "high", "ok"))
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake, cue)
    assert fake.calls[0][0][3] == h3.SFX_ONE_SHOT_SECONDS                              # about two seconds, not a whole clip
    target = h3.sfx_path(tmp_path, "scene1_shot1", "a")
    assert abs(ff.get_duration(target) - 5.0) < 0.1
    assert abs(_onset(target) - 3.0) < 0.1                                             # the sound begins at the found time
    assert json.loads(h3.sfx_cue_path(tmp_path, "scene1_shot1", "a").read_text())["at"] == 3.0


@needs_ffmpeg
def test_a_given_time_needs_no_search_and_no_key(tmp_path):
    d = _data(scenes=[_moment_scene(sfx_a_at=1.5)])
    fake = FakeSfx(extra=0.0)
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake)                              # no clip, no cue client: not needed
    assert abs(_onset(h3.sfx_path(tmp_path, "scene1_shot1", "a")) - 1.5) < 0.1


@needs_ffmpeg
def test_a_one_off_whose_time_is_not_found_is_left_out_and_not_searched_again(tmp_path, capsys):
    d = _data(scenes=[_moment_scene(), _scene(id="scene1_shot2", sfx_a="rain on a tin roof")])
    for sid in ("scene1_shot1",):
        _clip(h3.clip_path(tmp_path, sid, "a"))
    fake, cue = FakeSfx(), FakeCue((None, "high", "no coin is visible"), (None, "high", "no coin is visible"))
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake, cue)
    assert [j[0] for j in fake.calls[0]] == ["rain on a tin roof"]                      # only the ambience was made
    assert not h3.sfx_path(tmp_path, "scene1_shot1", "a").exists()
    assert "left out" in capsys.readouterr().out
    assert h3.sfx_cue(d["scenes"][0], "a", tmp_path) == ("none", None)
    cue2 = FakeCue()
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake, cue2)                        # again: nothing asked, nothing made
    assert not cue2.asked and len(fake.calls) == 1 and not h3.sfx_path(tmp_path, "scene1_shot1", "a").exists()


@needs_ffmpeg
def test_nothing_placeable_loads_no_sound_model(tmp_path):
    d = _data(scenes=[_moment_scene()])
    _clip(h3.clip_path(tmp_path, "scene1_shot1", "a"))
    fake = FakeSfx()
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake, FakeCue((None, "high", ""), (None, "high", "")))
    assert not fake.calls


@needs_ffmpeg
def test_a_moment_too_close_to_the_end_of_the_clip_is_left_out(tmp_path, capsys):
    d = _data(scenes=[_moment_scene(sfx_a_at=4.9)])
    fake = FakeSfx()
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake)
    assert not fake.calls and "too close to the end" in capsys.readouterr().out


def test_a_missing_clip_is_an_error_before_any_paid_call(tmp_path):
    d = _data(scenes=[_moment_scene()])
    cue = FakeCue()
    with pytest.raises(FileNotFoundError, match="Render the clip first"):
        h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, FakeSfx(), cue)
    assert not cue.asked


def test_the_preview_says_how_each_one_off_will_be_timed_and_searches_nothing(tmp_path, capsys):
    d = _data(scenes=[_moment_scene(), _scene(id="scene1_shot2", sfx_a="a click", sfx_a_moment="the icon appears", sfx_a_at=2.0)])
    cue = FakeCue()
    h3.sfx_clips(_vargs(execute=False), d, d["scenes"], tmp_path, FakeSfx(), cue)
    out = capsys.readouterr().out
    assert "will be searched" in out and "2.00 s, given" in out and "ambience" not in out and not cue.asked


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
                               sfx_volume=0.35), **kw})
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
                                sfx_volume=0.35), d, tmp_path)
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


def _project(client, **scene_kw):
    m = json.loads(frame_slice.EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    m["scenes"][0].update({**dict(sfx_a="a single coin dropping into a glass jar", sfx_b="a soft rubbery thud"), **scene_kw})
    r = client.post("/frame-slice/projects", json=m)
    assert r.status_code == 200, r.text
    return r.json()["project_id"]


def test_status_counts_the_effects_and_the_ones_already_made(client, tmp_path):
    pid = _project(client)
    st = client.get(f"/frame-slice/projects/{pid}").json()["status"]
    assert st["sfx_total"] == 2 and st["sfx_done"] == 0 and st["scenes"][0]["sfx"] == {"a": False, "b": False}
    assert st["sfx_left_out"] == 0 and st["scenes"][0]["sfx_cues"] == {}               # ambience has no cue
    (tmp_path / pid / "sfx").mkdir()
    (tmp_path / pid / "sfx" / "scene01_a.wav").write_bytes(b"w")
    assert client.get(f"/frame-slice/projects/{pid}").json()["status"]["sfx_done"] == 1


def test_status_shows_each_ones_time_and_counts_those_left_out(client):
    pid = _project(client, sfx_a_moment="the coin lands in the jar", sfx_b_moment="the jar thuds")
    d = frame_slice._project_dir(pid)
    first = client.get(f"/frame-slice/projects/{pid}").json()["manifest"]["scenes"][0]["id"]
    (d / "sfx").mkdir()
    (d / "sfx" / f"{first}_a.cue.json").write_text(json.dumps({"moment": "the coin lands in the jar", "at": None, "why": "x"}))
    st = client.get(f"/frame-slice/projects/{pid}").json()["status"]
    assert st["sfx_left_out"] == 1
    assert st["scenes"][0]["sfx_cues"]["a"]["state"] == "none" and st["scenes"][0]["sfx_cues"]["b"]["state"] == "unsearched"


def test_searching_for_moments_needs_the_openai_key_but_ambience_does_not(client, monkeypatch):
    monkeypatch.setattr(frame_slice.sfx_stable_audio_client, "model_ready", lambda: True)
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: {"ffmpeg": True})
    monkeypatch.setattr(frame_slice, "_run_stage", lambda *a, **k: {"log": "ok"})
    monkeypatch.setattr(frame_slice, "_openai_key_configured", lambda: False)
    ambience = _project(client)
    assert client.post(f"/frame-slice/projects/{ambience}/sfx", json={"execute": True}).status_code == 200
    one_off = _project(client, sfx_a_moment="the coin lands in the jar")
    r = client.post(f"/frame-slice/projects/{one_off}/sfx", json={"execute": True})
    assert r.status_code == 503 and "OpenAI" in r.json()["detail"]


def test_sfx_preview_is_free_and_lists_the_prompts(client):
    pid = _project(client)
    r = client.post(f"/frame-slice/projects/{pid}/sfx", json={})
    assert r.status_code == 200, r.text
    log = r.json()["log"]
    assert "Sound effect plan" in log and "a single coin dropping" in log and "Preview only" in log


def test_sfx_execute_needs_the_model_and_the_project_keeps_the_prompts(client, monkeypatch):
    pid = _project(client)
    assert client.get(f"/frame-slice/projects/{pid}").json()["manifest"]["scenes"][0]["sfx_b"] == "a soft rubbery thud"
    monkeypatch.setattr(frame_slice.sfx_stable_audio_client, "model_ready", lambda: False)
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: {"ffmpeg": True})
    r = client.post(f"/frame-slice/projects/{pid}/sfx", json={"execute": True})
    assert r.status_code == 503 and "Stable Audio Open" in r.json()["detail"]


def test_replace_makes_the_effects_again_and_touches_nothing_else(client, monkeypatch):
    pid = _project(client)
    d = frame_slice._project_dir(pid)
    first = client.get(f"/frame-slice/projects/{pid}").json()["manifest"]["scenes"][0]["id"]
    for rel in (f"sfx/{first}_a.wav", f"sfx/{first}_b.wav", f"sfx/{first}_a.cue.json", f"voice/{first}_a.wav", f"clips/{first}_a.webm"):
        (d / rel).parent.mkdir(exist_ok=True)
        (d / rel).write_bytes(b"x")
    monkeypatch.setattr(frame_slice.sfx_stable_audio_client, "model_ready", lambda: True)
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: {"ffmpeg": True})
    monkeypatch.setattr(frame_slice, "_run_stage", lambda *a, **k: {"log": "ok"})
    client.post(f"/frame-slice/projects/{pid}/sfx", json={"execute": True, "scene": [first]})
    assert (d / f"sfx/{first}_a.wav").exists()                            # kept: replace was not asked
    assert client.post(f"/frame-slice/projects/{pid}/sfx", json={"execute": True, "replace": True, "scene": [first]}).status_code == 200
    assert not (d / f"sfx/{first}_a.wav").exists() and not (d / f"sfx/{first}_b.wav").exists()
    assert not (d / f"sfx/{first}_a.cue.json").exists()                  # the time is looked for again too
    assert (d / f"voice/{first}_a.wav").exists() and (d / f"clips/{first}_a.webm").exists()


def test_the_defaults_report_whether_the_sound_model_is_here(client, monkeypatch):
    monkeypatch.setattr(frame_slice.sfx_stable_audio_client, "model_ready", lambda: True)
    assert client.get("/frame-slice/defaults").json()["capabilities"]["sfx_model"] is True


# ------------------------------------------------------------------ the vision model client
class _FakeOpenAI:
    answer: dict = {}
    sent: dict = {}

    def __init__(self, **kw):
        self.chat = self
        self.completions = self

    def create(self, **kw):
        type(self).sent = kw
        message = type("M", (), {"content": json.dumps(type(self).answer)})()
        return type("R", (), {"choices": [type("C", (), {"message": message})()]})()


def _frames(tmp_path, n=4):
    out = []
    for i in range(n):
        f = tmp_path / f"f{i}.png"
        f.write_bytes(b"png")
        out.append((i * 0.25, f))
    return out


def test_the_cue_client_needs_a_key_and_labels_every_frame_with_its_time(tmp_path, monkeypatch):
    from app.clients import sfx_cue_client as cue
    for name in ("HEYHI_OPENAI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cue, "REPO_ROOT", tmp_path)                       # no .env here to supply one
    with pytest.raises(cue.CueError, match="OpenAI API key"):
        cue.OpenAISfxCueClient()
    monkeypatch.setenv("HEYHI_OPENAI_API_KEY", "k")
    import openai
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    _FakeOpenAI.answer = {"found": True, "time": 0.5, "confidence": "high", "note": "lit"}
    assert cue.OpenAISfxCueClient().find_moment(_frames(tmp_path), "the bulb lights up", "a click", 1.0) == (0.5, "high", "lit")
    texts = [c["text"] for c in _FakeOpenAI.sent["messages"][1]["content"] if c["type"] == "text"]
    assert "time 0.75 s:" in texts and "the bulb lights up" in texts[0]
    assert _FakeOpenAI.sent["response_format"]["json_schema"]["strict"] is True


def test_the_cue_client_says_not_found_for_no_moment_or_a_time_outside_the_frames(tmp_path, monkeypatch):
    from app.clients import sfx_cue_client as cue
    monkeypatch.setenv("HEYHI_OPENAI_API_KEY", "k")
    import openai
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    client = cue.OpenAISfxCueClient()
    _FakeOpenAI.answer = {"found": False, "time": 0.0, "confidence": "high", "note": ""}
    assert client.find_moment(_frames(tmp_path), "m", "s", 1.0)[0] is None
    _FakeOpenAI.answer = {"found": True, "time": 9.0, "confidence": "high", "note": "x"}    # a time that was never offered
    assert client.find_moment(_frames(tmp_path), "m", "s", 1.0)[0] is None

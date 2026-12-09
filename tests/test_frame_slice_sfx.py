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
    return Namespace(**{**dict(execute=True, clip_seconds=5.0, seed=900, sfx_steps=50), **kw})


def _wav(path: Path, seconds: float, frequency=900, channels=2, rate=44100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency={frequency}:duration={seconds}",
                    "-ac", str(channels), "-ar", str(rate), str(path)], check=True)
    return path


def _clip(path: Path, seconds: float = 5.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size=320x180:rate=24",
                    "-pix_fmt", "yuv420p", "-f", "webm", str(path)], check=True)
    return path


def _rendered(tmp_path, scene="scene1_shot1"):
    for half in "ab":
        _clip(h3.clip_path(tmp_path, scene, half))


def _answer(ambience="", *effects):
    """What the vision model says; effects are (time, sound, confidence)."""
    return {"ambience": ambience, "effects": [{"time": t, "sound": s, "see": "something", "confidence": c} for t, s, c in effects]}


COIN = "a single coin dropping into a glass jar"
SILENT = _answer()


class FakeWatcher:
    """Stands in for the vision model: answers in turn and remembers what it was shown."""

    def __init__(self, *answers):
        self.answers, self.seen = list(answers), []

    def watch(self, frames, look, kind, context, seconds):
        self.seen.append({"times": [t for t, _ in frames], "look": look, "kind": kind, "context": context, "seconds": seconds})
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
def _trusted(look="realistic", ambience="", effects=(), first=0.0, last=4.75, seconds=5.0):
    return designer.keep_trusted(_answer(ambience, *effects), look, first, last, seconds, h3.SFX_MIN_ROOM, h3.SFX_MIN_GAP)


def test_a_confident_effect_at_a_frame_time_is_kept_in_time_order():
    got = _trusted(ambience="a quiet office hum", effects=[(3.0, "a heavy wooden door closing", "medium"), (1.25, COIN, "high")])
    assert got["ambience"] == "a quiet office hum" and got["dropped"] == []
    assert [(e["at"], e["sound"]) for e in got["effects"]] == [(1.25, COIN), (3.0, "a heavy wooden door closing")]


def test_an_effect_that_cannot_be_trusted_is_dropped_with_its_reason():
    got = _trusted(effects=[(2.0, COIN, "low"), (9.0, COIN, "high"), (0.1, COIN, "high"), (4.7, COIN, "high"),
                            (1.0, "soft background music with a coin", "high"), (1.5, "pop", "high"),
                            (2.5, "a springy boing as it lands", "high")])
    assert got["effects"] == []
    reasons = " | ".join(got["dropped"])
    for expect in ("low confidence", "no such frame", "too early", "too close to the end", "music", "needs 3 to 18", "cartoon"):
        assert expect in reasons


def test_the_same_cartoon_sound_is_fine_in_a_cartoon_and_slides_get_no_ambience():
    assert _trusted(look="illustrated", effects=[(2.0, "a springy boing as the jar lands", "high")])["effects"]
    got = _trusted(look="slides", ambience="a quiet room tone", effects=[(2.0, "a soft click and light whoosh", "high")])
    assert got["ambience"] == "" and got["effects"] and "none in a presentation" in got["dropped"][0]


def test_two_effects_on_one_moment_and_more_than_three_in_a_clip_are_thinned():
    got = _trusted(effects=[(1.0, COIN, "high"), (1.5, "a coin landing on a table", "high")])
    assert len(got["effects"]) == 1 and "too close" in got["dropped"][0]
    many = _trusted(effects=[(t, f"a short sound number {n} of wood", "high") for n, t in enumerate((0.5, 1.5, 2.5, 3.5, 4.2))])
    assert len(many["effects"]) == designer.MAX_EFFECTS


def test_the_prompt_is_written_for_the_look_and_the_kind_of_shot():
    cartoon, real = designer.system_prompt("illustrated", "action"), designer.system_prompt("realistic", "speaking")
    assert "cartoon sound design" in cartoon and "Never cartoon sounds" not in cartoon
    assert "Never cartoon sounds" in real and "cartoon sound design" not in real
    assert "talking on screen" in real and "VISIBLY HAPPEN" in real
    assert "interface sounds" in designer.system_prompt("slides", "speaking") and "[[" not in cartoon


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
def test_the_stage_watches_each_rendered_clip_and_makes_what_it_decided(tmp_path):
    d = _data(scenes=[_scene(kind="speaking", voice="Priya")])
    _rendered(tmp_path)
    watcher, fake = FakeWatcher(_answer("a quiet office hum", (3.0, COIN, "high")), SILENT), FakeSfx(extra=0.0)
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake, watcher)
    first = watcher.seen[0]
    assert len(watcher.seen) == 2 and first["times"][:3] == [0.0, 0.25, 0.5] and len(first["times"]) == 20   # 4 fps over the clip
    assert first["look"] == "realistic" and first["kind"] == "speaking" and first["seconds"] == 5.0
    assert "photoreal" in first["context"] and "A coin drops into a jar." in first["context"] and "Saving starts small." in first["context"]
    assert [(j[0], j[3]) for j in fake.calls[0]] == [("a quiet office hum", 5.0), (COIN, 2.0)]   # the ambience fills a clip; a one-off is short
    target = h3.sfx_path(tmp_path, "scene1_shot1", "a")
    assert abs(ff.get_duration(target) - 5.0) < 0.1 and abs(_onset(target) - 0.0) < 0.1          # the ambience starts at once
    assert not h3.sfx_path(tmp_path, "scene1_shot1", "b").exists()                               # a silent clip has no file
    assert h3.sfx_plan(tmp_path, "scene1_shot1", "b") == {"ambience": "", "effects": [], "dropped": []}


@needs_ffmpeg
def test_a_one_off_starts_where_the_clip_shows_it_happen(tmp_path):
    d = _data()
    _rendered(tmp_path)
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, FakeSfx(extra=0.0), FakeWatcher(_answer("", (3.0, COIN, "high")), SILENT))
    target = h3.sfx_path(tmp_path, "scene1_shot1", "a")
    assert abs(ff.get_duration(target) - 5.0) < 0.1 and abs(_onset(target) - 3.0) < 0.1


@needs_ffmpeg
def test_nothing_trusted_means_a_silent_clip_and_no_sound_model_is_loaded(tmp_path, capsys):
    d = _data()
    _rendered(tmp_path)
    fake = FakeSfx()
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, fake,
                 FakeWatcher(_answer("", (3.0, COIN, "low")), _answer("", (9.0, COIN, "high"))))
    out = capsys.readouterr().out
    assert not fake.calls and "low confidence" in out and "no such frame" in out and "Nothing to generate" in out
    assert not list((tmp_path / "sfx").glob("*.wav"))


@needs_ffmpeg
def test_the_stage_previews_for_free_and_never_watches_a_clip_twice(tmp_path, capsys):
    d, fake = _data(), FakeSfx(extra=0.0)
    _rendered(tmp_path)
    watcher = FakeWatcher(_answer("a quiet office hum"), _answer("", (3.0, COIN, "high")))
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
    _rendered(tmp_path)
    h3.sfx_clips(_vargs(), d, d["scenes"], tmp_path, FakeSfx(silent=True), FakeWatcher(_answer("", (3.0, COIN, "high")), SILENT))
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


def _frames(tmp_path, n=4):
    out = []
    for i in range(n):
        f = tmp_path / f"f{i}.png"
        f.write_bytes(b"png")
        out.append((i * 0.25, f))
    return out


def test_the_clip_client_needs_a_key_and_labels_every_frame_with_its_time(tmp_path, monkeypatch):
    for name in ("HEYHI_OPENAI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(designer, "REPO_ROOT", tmp_path)                    # no .env here to supply one
    with pytest.raises(designer.ClipError, match="OpenAI API key"):
        designer.OpenAISfxClipClient()
    monkeypatch.setenv("HEYHI_OPENAI_API_KEY", "k")
    import openai
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    _FakeOpenAI.answer = _answer("a quiet office hum", (0.5, COIN, "high"))
    got = designer.OpenAISfxClipClient().watch(_frames(tmp_path), "realistic", "action", "Video style: photoreal", 1.0)
    assert got == _FakeOpenAI.answer
    sent = _FakeOpenAI.sent
    texts = [c["text"] for c in sent["messages"][1]["content"] if c["type"] == "text"]
    assert "time 0.75 s:" in texts and "Video style: photoreal" in texts[0]
    assert "Never cartoon sounds" in sent["messages"][0]["content"] and sent["response_format"]["json_schema"]["strict"] is True


def test_an_answer_that_is_not_json_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("HEYHI_OPENAI_API_KEY", "k")
    import openai
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    _FakeOpenAI.answer = "not json"
    with pytest.raises(designer.ClipError, match="JSON"):
        designer.OpenAISfxClipClient().watch(_frames(tmp_path), "realistic", "action", "x", 1.0)

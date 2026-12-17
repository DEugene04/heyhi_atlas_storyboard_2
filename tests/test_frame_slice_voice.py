"""
Speaking shots end to end, without a GPU, a key or the network: the speech prompt, the blip muting
on synthetic audio, the voice stage with a fake converter, assemble's audio graph, and the API.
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
from app.utils import ffmpeg_utils as ff
from bench import h3_three_frame_pipeline as h3

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _sound(path: Path, parts: list[tuple[str, float]]) -> Path:
    """A wav made of ('tone' | 'silence', seconds) parts."""
    inputs, labels = [], ""
    for i, (kind, secs) in enumerate(parts):
        src = f"sine=frequency={300 + 100 * i}:duration={secs}" if kind == "tone" else f"anullsrc=r=24000:cl=mono:d={secs}"
        inputs += ["-f", "lavfi", "-i", src]
        labels += f"[{i}]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", f"{labels}concat=n={len(parts)}:v=0:a=1",
                    "-ar", "24000", "-ac", "1", str(path)], check=True)
    return path


def _first_silence(path: Path) -> tuple[float, float] | None:
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-af", "silencedetect=noise=-35dB:d=0.2",
                           "-f", "null", "-"], capture_output=True, text=True)
    s = re.search(r"silence_start:\s*(-?[0-9.]+)", proc.stderr)
    e = re.search(r"silence_end:\s*([0-9.]+)", proc.stderr)
    return (float(s.group(1)), float(e.group(1))) if s and e else None


# ------------------------------------------------------------------ the blip
@needs_ffmpeg
def test_a_stray_blip_before_the_line_is_muted_and_the_length_is_kept(tmp_path):
    src = _sound(tmp_path / "in.wav", [("tone", 0.15), ("silence", 0.5), ("tone", 1.5)])
    muted = ff.mute_leading_blip(src, tmp_path / "out.wav")
    assert 0.6 < muted < 0.7                                   # up to where the real speech starts
    start, end = _first_silence(tmp_path / "out.wav")
    assert start <= 0.05 and end > 0.6                         # the blip is now silence
    assert abs(ff.get_duration(tmp_path / "out.wav") - ff.get_duration(src)) < 0.05


@needs_ffmpeg
def test_real_speech_at_the_start_and_leading_silence_are_left_alone(tmp_path):
    speech_first = _sound(tmp_path / "a.wav", [("tone", 1.0), ("silence", 0.5), ("tone", 1.0)])
    assert ff.mute_leading_blip(speech_first, tmp_path / "a_out.wav") == 0.0     # first sound is 1 s: speech
    quiet_first = _sound(tmp_path / "b.wav", [("silence", 0.5), ("tone", 1.0)])
    assert ff.mute_leading_blip(quiet_first, tmp_path / "b_out.wav") == 0.0
    assert (tmp_path / "a_out.wav").is_file() and (tmp_path / "b_out.wav").is_file()


@needs_ffmpeg
def test_a_lone_blip_with_nothing_after_it_is_not_erased(tmp_path):
    only = _sound(tmp_path / "c.wav", [("tone", 0.15), ("silence", 1.0)])
    assert ff.mute_leading_blip(only, tmp_path / "c_out.wav") == 0.0


# ------------------------------------------------------------------ the prompt
def _speaking(**kw):
    scene = {"id": "scene1_shot1", "kind": "speaking", "voice": "Alex", "start": "s", "middle": "m", "end": "e",
             "motion_a": "Alex raises one open hand.", "motion_b": "Alex nods once.",
             "line_a": "Vague feedback leaves people guessing.", "line_b": 'Name one "next step".'}
    return {**scene, **kw}


def _data(**kw):
    return {"style": "photoreal", "look": "realistic", "scenes": [_speaking()], **kw}


def test_speaking_prompt_carries_the_line_in_speech_tags_and_the_action():
    d = _data()
    a = h3.video_prompt(d, d["scenes"][0], "a")
    assert "<d>[en] Vague feedback leaves people guessing.</d>" in a
    assert "Alex raises one open hand." in a and "Alex speaks to camera" in a and "realistic take" in a
    assert "lips stay closed" in a and "camera is locked" in a
    assert "<d>[en] Name one 'next step'.</d>" in h3.video_prompt(d, d["scenes"][0], "b")   # quotes cannot break the tag


def test_dialogue_speakers_address_each_other_and_other_languages_are_named():
    d = _data(format="dialogue", language="Thai")
    a = h3.video_prompt(d, d["scenes"][0], "a")
    assert "to the person they are facing" in a and "<d>[Thai]" in a and "clear Thai" in a


def test_illustrated_speaking_shots_use_the_animated_wording():
    d = _data(look="illustrated")
    assert "animated take" in h3.video_prompt(d, d["scenes"][0], "a")


def test_a_speaking_scene_needs_its_line_and_a_character():
    d = _data(scenes=[_speaking(line_a="")])
    with pytest.raises(ValueError, match="no line_a"):
        h3.video_prompt(d, d["scenes"][0], "a")
    d = _data(scenes=[_speaking(voice="narrator")])
    with pytest.raises(ValueError, match="speaking character"):
        h3.video_prompt(d, d["scenes"][0], "a")


def test_own_prompt_wins_and_other_kinds_keep_the_standard_prompt():
    d = _data()
    own = {**d["scenes"][0], "video_prompt_a": "  my prompt  "}
    assert h3.video_prompt(d, own, "a") == "my prompt"
    action = {**d["scenes"][0], "kind": "action"}
    assert "<d>" not in h3.video_prompt(d, action, "a") and "subject_definitions" in h3.video_prompt(d, action, "a")


def test_unknown_kind_is_rejected_by_the_loader(tmp_path):
    m = json.loads(frame_slice.EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    m["scenes"][0]["kind"] = "monologue"
    path = tmp_path / "m.json"
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="kind"):
        h3.load_manifest(path)


# ------------------------------------------------------------------ the voice stage
class FakeSTS:
    def __init__(self, tmp_path):
        self.calls, self.tmp = [], tmp_path

    def convert(self, wav_path, voice_id):
        received = self.tmp / f"received{len(self.calls)}.wav"
        shutil.copyfile(wav_path, received)
        self.calls.append((received, voice_id))
        return _sound(self.tmp / f"converted{len(self.calls)}.wav", [("tone", 3.0)]).read_bytes()


def _clip(path: Path, with_blip=True):
    """A stand-in H3 clip: video plus audio that starts with a stray blip, like the real one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = _sound(path.with_suffix(".wav"), [("tone", 0.15), ("silence", 0.5), ("tone", 2.0), ("silence", 1.0)])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=64x64:d=3.65:r=24",
                    "-i", str(audio), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-f", "mp4", str(path)], check=True)


def _vargs(**kw):
    return Namespace(**{**dict(execute=True, clip_seconds=5.0), **kw})


@needs_ffmpeg
def test_voice_stage_converts_each_speaking_clip_and_fits_it_to_a_timeline_slot(tmp_path):
    d = _data(voices={"Alex": "voice_alex"})
    sts = FakeSTS(tmp_path)
    for phase in ("a", "b"):
        _clip(h3.clip_path(tmp_path, "scene1_shot1", phase))
    h3.voice_clips(_vargs(), d, d["scenes"], tmp_path, sts)
    assert [c[1] for c in sts.calls] == ["voice_alex", "voice_alex"]
    out = h3.voice_path(tmp_path, "scene1_shot1", "a")
    assert out.is_file() and abs(ff.get_duration(out) - 5.0) < 0.1          # exactly one 5 s slot, padded
    # the converter was given the cleaned audio: the stray blip at the start already muted
    vol = subprocess.run(["ffmpeg", "-hide_banner", "-t", "0.3", "-i", str(sts.calls[0][0]), "-af", "volumedetect",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    assert float(re.search(r"mean_volume:\s*(-?[0-9.]+|-inf)", vol).group(1).replace("-inf", "-99")) < -60


@needs_ffmpeg
def test_voice_stage_is_resumable_and_previews_for_free(tmp_path, capsys):
    d = _data(voices={"Alex": "voice_alex"})
    _clip(h3.clip_path(tmp_path, "scene1_shot1", "a"))
    _clip(h3.clip_path(tmp_path, "scene1_shot1", "b"))
    sts = FakeSTS(tmp_path)
    h3.voice_clips(_vargs(execute=False), d, d["scenes"], tmp_path, sts)
    assert not sts.calls and "Preview only" in capsys.readouterr().out
    h3.voice_clips(_vargs(), d, d["scenes"], tmp_path, sts)
    assert len(sts.calls) == 2
    h3.voice_clips(_vargs(), d, d["scenes"], tmp_path, sts)
    assert len(sts.calls) == 2 and "already exist" in capsys.readouterr().out


def test_voice_stage_names_every_character_without_a_voice_before_any_paid_call(tmp_path):
    d = _data(scenes=[_speaking(), _speaking(id="scene1_shot2", voice="Sam")], voices={"Alex": "v"})
    with pytest.raises(ValueError, match="Sam"):
        h3.voice_clips(_vargs(), d, d["scenes"], tmp_path, FakeSTS(tmp_path))


def test_voice_stage_needs_the_clip_rendered_first(tmp_path):
    d = _data(voices={"Alex": "v"})
    with pytest.raises(FileNotFoundError, match="Render the clip first"):
        h3.voice_clips(_vargs(), d, d["scenes"], tmp_path, FakeSTS(tmp_path))


def test_narrator_shots_are_not_voiced(tmp_path, capsys):
    d = _data(scenes=[_speaking(kind="action", voice="narrator")])
    h3.voice_clips(_vargs(), d, d["scenes"], tmp_path, FakeSTS(tmp_path))
    assert "No speaking scenes" in capsys.readouterr().out


# ------------------------------------------------------------------ the narrator
class FakeTTS:
    def __init__(self, tmp_path, seconds=3.0):
        self.calls, self.tmp, self.seconds = [], tmp_path, seconds

    def speak(self, text, voice_id, *, previous_text=None, next_text=None):
        self.calls.append((text, voice_id, previous_text, next_text))
        return _sound(self.tmp / f"take{len(self.calls)}.wav", [("tone", self.seconds)]).read_bytes()


def _narrated(**kw):
    return _speaking(kind="action", voice="narrator", **kw)


@needs_ffmpeg
def test_narrator_reads_each_narrated_half_in_the_chosen_voice_with_neighbouring_lines(tmp_path):
    d = _data(scenes=[_narrated(), _speaking(id="scene1_shot2"),
                      _narrated(id="scene1_shot3", line_a="Third.", line_b="Fourth.")], voices={"narrator": "voice_n"})
    tts = FakeTTS(tmp_path)
    h3.narrate_clips(_vargs(), d, d["scenes"], tmp_path, tts)
    assert [c[0] for c in tts.calls] == ["Vague feedback leaves people guessing.", 'Name one "next step".', "Third.", "Fourth."]
    assert {c[1] for c in tts.calls} == {"voice_n"}                       # the speaking shot is not narrated
    assert tts.calls[0][2] is None and tts.calls[1][2] == "Vague feedback leaves people guessing."
    assert tts.calls[1][3] == "Third." and tts.calls[3][3] is None        # context spans the whole narrator script
    out = h3.narration_path(tmp_path, "scene1_shot1", "a")
    assert abs(ff.get_duration(out) - 5.0) < 0.1                          # one 5 s slot, padded
    assert not h3.narration_path(tmp_path, "scene1_shot2", "a").exists()


@needs_ffmpeg
def test_a_long_take_is_sped_up_to_fit_but_a_far_too_long_line_is_refused(tmp_path):
    d = _data(scenes=[_narrated()], voices={"narrator": "v"})
    h3.narrate_clips(_vargs(), d, d["scenes"], tmp_path, FakeTTS(tmp_path, seconds=4.6))     # a little over the 4.2 s free: sped up, fits
    assert abs(ff.get_duration(h3.narration_path(tmp_path, "scene1_shot1", "a")) - 5.0) < 0.1
    d2 = _data(scenes=[_narrated(id="scene2_shot1")], voices={"narrator": "v"})
    with pytest.raises(ValueError, match="shorten the line"):
        h3.narrate_clips(_vargs(), d2, d2["scenes"], tmp_path, FakeTTS(tmp_path, seconds=8.0))


@needs_ffmpeg
def test_the_narrator_waits_before_speaking_and_stops_before_the_clip_ends(tmp_path):
    import wave
    import numpy as np
    d = _data(scenes=[_narrated()], voices={"narrator": "v"})
    h3.narrate_clips(_vargs(), d, d["scenes"], tmp_path, FakeTTS(tmp_path, seconds=3.0))
    with wave.open(str(h3.narration_path(tmp_path, "scene1_shot1", "a"))) as w:
        rate = w.getframerate()
        pcm = np.abs(np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16))
    loud = np.nonzero(pcm > 500)[0]
    assert loud[0] / rate >= h3.NARRATOR_LEAD - 0.05          # a beat of quiet first
    assert loud[-1] / rate <= 5.0 - h3.NARRATOR_TAIL + 0.05   # then a breath at the end


@needs_ffmpeg
def test_narration_is_resumable_and_previews_for_free(tmp_path, capsys):
    d = _data(scenes=[_narrated()], voices={"narrator": "v"})
    tts = FakeTTS(tmp_path)
    h3.narrate_clips(_vargs(execute=False), d, d["scenes"], tmp_path, tts)
    assert not tts.calls and "Preview only" in capsys.readouterr().out
    h3.narrate_clips(_vargs(), d, d["scenes"], tmp_path, tts)
    h3.narrate_clips(_vargs(), d, d["scenes"], tmp_path, tts)
    assert len(tts.calls) == 2 and "already exists" in capsys.readouterr().out


def test_narration_needs_a_voice_and_lines_before_any_paid_call(tmp_path):
    with pytest.raises(ValueError, match="No narrator voice"):
        h3.narrate_clips(_vargs(), _data(scenes=[_narrated()]), [_narrated()], tmp_path, FakeTTS(tmp_path))
    d = _data(scenes=[_narrated(line_b="")], voices={"narrator": "v"})
    tts = FakeTTS(tmp_path)
    with pytest.raises(ValueError, match="line_b"):
        h3.narrate_clips(_vargs(), d, d["scenes"], tmp_path, tts)
    assert not tts.calls


def test_assemble_places_narration_at_its_clips_start(tmp_path, capsys):
    d = _data(scenes=[_speaking(), _narrated(id="scene1_shot2")])
    for sc in d["scenes"]:
        for phase, _, _ in h3.scene_halves(sc):
            h3.clip_path(tmp_path, sc["id"], phase).parent.mkdir(parents=True, exist_ok=True)
            h3.clip_path(tmp_path, sc["id"], phase).write_bytes(b"x")
    h3.narration_path(tmp_path, "scene1_shot2", "b").parent.mkdir(parents=True, exist_ok=True)
    h3.narration_path(tmp_path, "scene1_shot2", "b").write_bytes(b"w")
    h3.assemble_video(Namespace(execute=False, seconds=5.0, clip_seconds=5.0, voice=None, music=None, music_volume=0.1,
                                sfx_volume=0.35, subtitles="none", output_resolution="720P"), d, tmp_path)
    out = capsys.readouterr().out
    assert "adelay=15000|15000" in out and "adelay=10000" not in out       # clip index 3 = 15 s


# ------------------------------------------------------------------ assemble
def _assemble(tmp_path, capsys, data, voices=(), **kw):
    for sc in data["scenes"]:
        for phase, _, _ in h3.scene_halves(sc):
            h3.clip_path(tmp_path, sc["id"], phase).parent.mkdir(parents=True, exist_ok=True)
            h3.clip_path(tmp_path, sc["id"], phase).write_bytes(b"x")
    for sid, phase in voices:
        h3.voice_path(tmp_path, sid, phase).parent.mkdir(parents=True, exist_ok=True)
        h3.voice_path(tmp_path, sid, phase).write_bytes(b"w")
    args = Namespace(**{**dict(execute=False, seconds=5.0, clip_seconds=5.0, voice=None, music=None, music_volume=0.1,
                             sfx_volume=0.35, subtitles="none", output_resolution="720P"), **kw})
    h3.assemble_video(args, data, tmp_path)
    return capsys.readouterr().out


def test_assemble_places_each_character_voice_at_its_clips_start(tmp_path, capsys):
    d = _data(scenes=[_speaking(), _speaking(id="scene1_shot2", kind="action", voice="narrator"),
                      _speaking(id="scene1_shot3", voice="Sam")])
    out = _assemble(tmp_path, capsys, d, voices=[("scene1_shot1", "a"), ("scene1_shot1", "b"), ("scene1_shot3", "a")])
    # clips 0,1 = shot1 a,b; 2,3 = shot2; 4,5 = shot3 -> shot3 'a' starts at 20 s
    assert "adelay=0|0" in out and "adelay=5000|5000" in out and "adelay=20000|20000" in out
    assert "adelay=15000" not in out and "amix=inputs=3" in out
    assert "afade=t=out:st=4.94:d=0.06" in out                     # no click at the end of a slot
    assert "-map [aout]" in out.replace("'", "").replace('"', "")


def test_assemble_without_voices_is_still_silent(tmp_path, capsys):
    out = _assemble(tmp_path, capsys, _data())
    assert "-an" in out and "adelay" not in out and "[aout]" not in out


def test_character_voices_mix_with_a_narration_file_and_music(tmp_path, capsys):
    narr, music = tmp_path / "n.wav", tmp_path / "m.wav"
    narr.write_bytes(b"n"); music.write_bytes(b"m")
    out = _assemble(tmp_path, capsys, _data(), voices=[("scene1_shot1", "a")], voice=narr, music=music)
    assert "[voice]" in out and "[speech]" in out and "[music]" in out and "volume=0.1" in out


def test_music_alone_still_needs_something_spoken(tmp_path, capsys):
    music = tmp_path / "m.wav"
    music.write_bytes(b"m")
    with pytest.raises(ValueError, match="Music requires"):
        _assemble(tmp_path, capsys, _data(), music=music)
    _assemble(tmp_path, capsys, _data(), voices=[("scene1_shot1", "b")], music=music)      # speaking clip counts


# ------------------------------------------------------------------ the API
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(frame_slice, "FS_ROOT", tmp_path)
    import main
    return TestClient(main.app)


def _project(client, voices=None, **scene_kw):
    m = json.loads(frame_slice.EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    m["look"], m["format"], m["language"] = "realistic", "presenter", "English"
    m["voices"] = voices or {}
    m["scenes"][0].update({**dict(kind="speaking", voice="Alex", line_a="One.", line_b="Two."), **scene_kw})
    r = client.post("/frame-slice/projects", json=m)
    assert r.status_code == 200, r.text
    return r.json()["project_id"]


def test_project_keeps_language_format_and_voices(client):
    pid = _project(client, voices={"Alex": "voice_alex"})
    m = client.get(f"/frame-slice/projects/{pid}").json()["manifest"]
    assert (m["look"], m["format"], m["language"], m["voices"]) == ("realistic", "presenter", "English", {"Alex": "voice_alex"})


def test_status_counts_speaking_clips_that_have_their_voice(client, tmp_path):
    pid = _project(client)
    st = client.get(f"/frame-slice/projects/{pid}").json()["status"]
    assert st["voices_total"] == 2 and st["voices_done"] == 0 and st["scenes"][0]["voices"] == {"a": False, "b": False}
    (tmp_path / pid / "voice").mkdir()
    (tmp_path / pid / "voice" / "scene01_a.wav").write_bytes(b"w")
    st = client.get(f"/frame-slice/projects/{pid}").json()["status"]
    assert st["voices_done"] == 1


def test_voice_preview_is_free_and_lists_the_plan(client, tmp_path):
    pid = _project(client, voices={"Alex": "voice_alex"})
    r = client.post(f"/frame-slice/projects/{pid}/voice", json={})
    assert r.status_code == 200 and "Preview only" in r.json()["log"]


def test_voice_without_a_chosen_voice_is_422_naming_the_character(client):
    pid = _project(client)
    r = client.post(f"/frame-slice/projects/{pid}/voice", json={})
    assert r.status_code == 422 and "Alex" in r.json()["detail"]


def test_voice_execute_needs_the_elevenlabs_key(client, monkeypatch):
    pid = _project(client, voices={"Alex": "v"})
    monkeypatch.setattr(frame_slice, "_elevenlabs_key_configured", lambda: False)
    r = client.post(f"/frame-slice/projects/{pid}/voice", json={"execute": True})
    assert r.status_code == 503 and "ElevenLabs" in r.json()["detail"]
    assert client.get("/frame-slice/voices").status_code == 503


def test_voices_endpoint_lists_the_account_voices_by_name(client, monkeypatch):
    monkeypatch.setattr(frame_slice, "_elevenlabs_key_configured", lambda: True)
    from app.clients import sts_elevenlabs_client as sts

    class Fake:
        def __init__(self, *a, **k): pass
        def list_voices(self):
            return [{"voice_id": "b", "name": "Bella", "preview_url": "u", "languages": ["en"], "gender": "female"},
                    {"voice_id": "a", "name": "adam", "preview_url": "u", "languages": ["en"], "gender": "male"}]
    monkeypatch.setattr(sts, "ElevenLabsSTSClient", Fake)
    rows = client.get("/frame-slice/voices").json()
    assert [r["name"] for r in rows] == ["adam", "Bella"] and set(rows[0]) == {"voice_id", "name", "gender", "languages", "preview_url"}


def test_the_project_shows_the_exact_video_prompts_including_the_dialogue(client):
    pid = _project(client, voices={"Alex": "v"})
    vp = client.get(f"/frame-slice/projects/{pid}").json()["video_prompts"]
    assert "<d>[en] One.</d>" in vp["scene01"]["a"]["prompt"] and "<d>[en] Two.</d>" in vp["scene01"]["b"]["prompt"]
    assert "<d>" not in vp["scene02"]["a"]["prompt"]                      # a narrator shot has no speech tag


def test_a_speaking_half_without_a_line_reports_why_instead_of_failing(client):
    pid = _project(client, line_a="")
    vp = client.get(f"/frame-slice/projects/{pid}").json()["video_prompts"]
    assert "no line_a" in vp["scene01"]["a"]["error"] and "prompt" in vp["scene01"]["b"]


def test_narrate_endpoint_previews_and_status_counts_narrated_lines(client, monkeypatch):
    pid = _project(client, voices={"narrator": "v"}, kind="action", voice="narrator", line_a="One.", line_b="Two.")
    status = client.get(f"/frame-slice/projects/{pid}").json()["status"]
    assert status["narration_total"] >= 2 and status["narration_done"] == 0
    first = client.get(f"/frame-slice/projects/{pid}").json()["manifest"]["scenes"][0]["id"]
    r = client.post(f"/frame-slice/projects/{pid}/narrate", json={"scene": [first]})
    assert r.status_code == 200, r.text
    assert "Narration plan" in r.json()["log"] and "Preview only" in r.json()["log"]
    monkeypatch.setattr(frame_slice, "_elevenlabs_key_configured", lambda: False)
    assert client.post(f"/frame-slice/projects/{pid}/narrate", json={"execute": True}).status_code == 503


def test_replace_voices_the_narration_again_and_touches_nothing_else(client, monkeypatch):
    pid = _project(client, voices={"narrator": "v"}, kind="action", voice="narrator", line_a="One.", line_b="Two.")
    d = frame_slice._project_dir(pid)
    first = client.get(f"/frame-slice/projects/{pid}").json()["manifest"]["scenes"][0]["id"]
    for rel in (f"narration/{first}_a.wav", f"narration/{first}_b.wav", f"clips/{first}_a.webm", f"images/{first}_start.png"):
        (d / rel).parent.mkdir(exist_ok=True)
        (d / rel).write_bytes(b"x")
    monkeypatch.setattr(frame_slice, "_elevenlabs_key_configured", lambda: True)
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: {"ffmpeg": True})
    monkeypatch.setattr(frame_slice, "_run_stage", lambda *a, **k: {"log": "ok"})
    client.post(f"/frame-slice/projects/{pid}/narrate", json={"execute": True, "scene": [first]})
    assert (d / f"narration/{first}_a.wav").exists()                      # kept: replace was not asked
    assert client.post(f"/frame-slice/projects/{pid}/narrate",
                       json={"execute": True, "replace": True, "scene": [first]}).status_code == 200
    assert not (d / f"narration/{first}_a.wav").exists() and not (d / f"narration/{first}_b.wav").exists()
    assert (d / f"clips/{first}_a.webm").exists() and (d / f"images/{first}_start.png").exists()


def test_the_video_description_is_saved_with_the_project(client):
    m = json.loads(frame_slice.EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    pid = client.post("/frame-slice/projects", json={**m, "brief": "Explain photosynthesis.", "audience": "students",
                                                      "visual_style": "bright"}).json()["project_id"]
    saved = client.get(f"/frame-slice/projects/{pid}").json()["manifest"]
    assert (saved["brief"], saved["audience"], saved["visual_style"]) == ("Explain photosynthesis.", "students", "bright")


@needs_ffmpeg
def test_a_stray_click_after_the_line_is_cut_but_the_last_word_is_kept(tmp_path):
    take = _sound(tmp_path / "t.wav", [("tone", 2.0), ("silence", 0.3), ("tone", 0.08), ("silence", 0.2)])
    assert abs(h3.speech_end(take) - 2.0) < 0.05                     # the 80 ms blip after the gap is dropped
    word = _sound(tmp_path / "w.wav", [("tone", 2.0), ("silence", 0.05), ("tone", 0.3)])
    assert abs(h3.speech_end(word) - 2.35) < 0.05                    # a real, longer ending right after is kept
    plain = _sound(tmp_path / "p.wav", [("tone", 1.5)])
    assert abs(h3.speech_end(plain) - 1.5) < 0.05
    d = _data(scenes=[_narrated()], voices={"narrator": "v"})
    h3.narrate_clips(_vargs(), d, d["scenes"], tmp_path, type("T", (), {"speak": lambda self, *a, **k: take.read_bytes()})())
    assert abs(ff.get_duration(h3.narration_path(tmp_path, "scene1_shot1", "a")) - 5.0) < 0.1

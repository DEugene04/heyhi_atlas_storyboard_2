"""
Style-sheet workflow of bench/h3_three_frame_pipeline.py, with a fake image client:
no network, no key, no credits. Pins the dependency graph that makes parallel
generation safe (sheet -> start, start -> middle, middle+start -> end) and the review gate.
"""
from __future__ import annotations

import base64
import json
import threading
import time
from argparse import Namespace
from pathlib import Path

import pytest

from bench import h3_three_frame_pipeline as h3

EXAMPLE = Path(h3.__file__).parent / "examples" / "h3_sheet_example.json"
PNG = base64.b64encode(b"png").decode()


class FakeImages:
    def __init__(self, fail_on=None):
        self.calls, self.lock, self.fail_on = [], threading.Lock(), fail_on
        self.live = self.peak = 0

    def _run(self, kind, prompt, names):
        with self.lock:
            self.live += 1
            self.peak = max(self.peak, self.live)
        time.sleep(0.02)
        with self.lock:
            self.live -= 1
            self.calls.append((kind, prompt, names))
        if self.fail_on and self.fail_on in prompt:
            raise RuntimeError("boom")
        return type("R", (), {"data": [type("D", (), {"b64_json": PNG})()]})()

    def generate(self, **kw):
        return self._run("generate", kw["prompt"], [])

    def edit(self, **kw):
        return self._run("edit", kw["prompt"], [Path(f.name).name for f in kw["image"]])


class FakeClient:
    def __init__(self, **kw):
        self.images = FakeImages(**kw)


def _args(**kw):
    base = dict(execute=True, image_model="m", image_size="s", image_quality="medium",
                style_reference=None, workers=4)
    return Namespace(**{**base, **kw})


@pytest.fixture
def data():
    return h3.load_manifest(EXAMPLE)


def test_example_manifest_is_valid(data):
    assert "sheet" in data and len(data["scenes"]) == 3


@pytest.mark.parametrize("sheet", [[], {}, {"palette": 3}, {"characters": "a"}, {"props": [""]}])
def test_bad_sheet_is_rejected(tmp_path, data, sheet):
    data["sheet"] = sheet
    path = tmp_path / "m.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        h3.load_manifest(path)


def test_sheet_prompt_carries_palette_items_and_no_text_rule(data):
    prompt = h3.sheet_prompt(data)
    assert "#2F7F86" in prompt and "teal cube mascot" in prompt and "magnifying glass" in prompt
    assert "No words" in prompt


def test_sheet_stage_is_text_to_image_and_kept_on_rerun(tmp_path, data):
    client = FakeClient()
    h3.generate_sheet(_args(), data, tmp_path, client)
    assert client.images.calls[0][0] == "generate" and h3.sheet_path(tmp_path).is_file()
    h3.generate_sheet(_args(), data, tmp_path, client)
    assert len(client.images.calls) == 1


def test_frames_are_gated_on_the_sheet(tmp_path, data):
    with pytest.raises(FileNotFoundError, match="sheet"):
        h3.generate_frames(_args(), data, data["scenes"], tmp_path, FakeClient())


def test_frames_preview_does_not_call_the_api(tmp_path, data, capsys):
    client = FakeClient()
    h3.generate_frames(_args(execute=False), data, data["scenes"], tmp_path, client)
    assert not client.images.calls and "Style sheet missing" in capsys.readouterr().out


def test_reference_graph_and_parallel_scenes(tmp_path, data):
    h3.sheet_path(tmp_path).parent.mkdir(parents=True)
    h3.sheet_path(tmp_path).write_bytes(b"sheet")
    client = FakeClient()
    h3.generate_frames(_args(workers=3), data, data["scenes"], tmp_path, client)
    calls = client.images.calls
    assert len(calls) == 9 and client.images.peak > 1            # scenes overlap in time
    assert all(kind == "edit" for kind, _, _ in calls)           # every frame is an edit now
    by_name = {}
    for _, _, names in calls:
        by_name.setdefault(tuple(names), 0)
        by_name[tuple(names)] += 1
    assert by_name[("style_sheet.png",)] == 3                    # each start references only the sheet
    for sid in ("scene01", "scene02", "scene03"):
        assert by_name[(f"{sid}_start.png",)] == 1
        assert by_name[(f"{sid}_middle.png",)] == 1                # the end frame continues from the middle only
    assert all(h3.frame_path(tmp_path, s["id"], p).is_file()
               for s in data["scenes"] for p in ("start", "middle", "end"))
    start_prompt = next(p for _, p, n in calls if n == ["style_sheet.png"])
    assert "Do NOT copy the page's grid" in start_prompt


def test_one_failed_scene_keeps_the_others(tmp_path, data):
    h3.sheet_path(tmp_path).parent.mkdir(parents=True)
    h3.sheet_path(tmp_path).write_bytes(b"sheet")
    broken = data["scenes"][1]["start"][:40]
    with pytest.raises(RuntimeError, match="scene02"):
        h3.generate_frames(_args(), data, data["scenes"], tmp_path, FakeClient(fail_on=broken))
    assert h3.frame_path(tmp_path, "scene01", "end").is_file()
    assert h3.frame_path(tmp_path, "scene03", "end").is_file()
    assert not h3.frame_path(tmp_path, "scene02", "start").exists()


def test_style_reference_conflicts_with_a_sheet(tmp_path, data):
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"x")
    with pytest.raises(ValueError, match="sheet"):
        h3.generate_frames(_args(style_reference=ref), data, data["scenes"], tmp_path, FakeClient())


def test_no_sheet_keeps_the_old_behaviour(tmp_path):
    data = h3.load_manifest(Path(h3.__file__).parent / "examples" / "h3_three_frame_example.json")
    client = FakeClient()
    h3.generate_frames(_args(), data, data["scenes"], tmp_path, client)
    kinds = [k for k, _, _ in client.images.calls]
    assert kinds.count("generate") == 2 and kinds.count("edit") == 4


def _write(tmp_path, scenes, **extra):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"scenes": scenes, **extra}))
    return h3.load_manifest(path)


def test_uploaded_frames_are_kept_and_missing_ones_are_reported(tmp_path):
    out = tmp_path / "out"
    data = _write(tmp_path, [{"id": "p1", "shape": "pair", "upload": ["start", "end"],
                              "video_prompt_a": "walk"}])
    client = FakeClient()
    with pytest.raises(FileNotFoundError, match="p1 start, p1 end"):
        h3.generate_frames(_args(), data, data["scenes"], out, client)
    for phase in ("start", "end"):
        h3.frame_path(out, "p1", phase).parent.mkdir(parents=True, exist_ok=True)
        h3.frame_path(out, "p1", phase).write_bytes(b"x")
    h3.generate_frames(_args(), data, data["scenes"], out, client)
    assert not client.images.calls


def test_partly_uploaded_scene_generates_only_what_is_missing(tmp_path):
    out = tmp_path / "out"
    data = _write(tmp_path, [{"id": "s1", "upload": ["start"], "middle": "m", "end": "e",
                              "motion_a": "a", "motion_b": "b"}], style="flat")
    h3.frame_path(out, "s1", "start").parent.mkdir(parents=True)
    h3.frame_path(out, "s1", "start").write_bytes(b"mine")
    client = FakeClient()
    h3.generate_frames(_args(), data, data["scenes"], out, client)
    assert [n for _, _, n in client.images.calls] == [["s1_start.png"], ["s1_middle.png"]]
    assert h3.frame_path(out, "s1", "start").read_bytes() == b"mine"


def test_custom_video_prompt_replaces_the_template(tmp_path):
    data = _write(tmp_path, [{"id": "s1", "upload": ["start", "middle", "end"],
                              "video_prompt_a": " Do this. ", "video_prompt_b": "Then that."}], style="")
    scene = data["scenes"][0]
    assert h3.video_prompt(data, scene, "a") == "Do this."


# ------------------------------------------------------------- render progress
def test_progress_line_estimates_the_time_left():
    line = h3.progress_line(3, 15, 840)
    assert "3/15" in line and "elapsed 14m 00s" in line and "about 56m 00s left" in line and "4m 40s per clip" in line


def test_render_prints_a_counter_and_progress_per_clip(tmp_path, capsys, monkeypatch):
    data = _write(tmp_path, [{"id": f"p{i}", "shape": "pair", "upload": ["start", "end"],
                              "video_prompt_a": "go"} for i in (1, 2)])
    out = tmp_path / "out"
    for sc in data["scenes"]:
        for phase in ("start", "end"):
            h3.frame_path(out, sc["id"], phase).parent.mkdir(parents=True, exist_ok=True)
            h3.frame_path(out, sc["id"], phase).write_bytes(b"x")

    class FakeVideo:
        def generate(self, prompt, refs, **kw):
            kw["on_status"]("generating", 31.0)          # a poll mid-render
            return {"webm_bytes": b"webm", "generation_seconds": 60}

    monkeypatch.setattr(h3, "h3_client", lambda *a, **k: FakeVideo())
    args = Namespace(execute=True, seconds=5, server_url="http://gpu.invalid:8002", runner=Path("/none"),
                     steps=12, resolution="768P", seed=900)
    h3.render_video(args, data, data["scenes"], out)
    text = capsys.readouterr().out
    assert "[1/2] p1 a" in text and "[2/2] p2 a" in text
    assert "Progress 1/2 clips" in text and "Progress 2/2 clips" in text
    assert "... generating, 0m 31s so far" in text


def test_render_resumes_where_it_was_cut(tmp_path, monkeypatch, capsys):
    data = {"style": "s", "scenes": [{"id": f"p{i}", "shape": "pair", "upload": ["start", "end"],
                                      "video_prompt_a": "go"} for i in (1, 2, 3)]}
    out = tmp_path / "out"
    for sc in data["scenes"]:
        for phase in ("start", "end"):
            h3.frame_path(out, sc["id"], phase).parent.mkdir(parents=True, exist_ok=True)
            h3.frame_path(out, sc["id"], phase).write_bytes(b"x")
    h3.clip_path(out, "p1", "a").parent.mkdir(parents=True, exist_ok=True)
    h3.clip_path(out, "p1", "a").write_bytes(b"finished")                       # rendered before the cut
    stale = h3.clip_path(out, "p2", "a").with_name("p2_a.webm.part")
    stale.write_bytes(b"half")                                                  # a write the cut interrupted
    made = []

    class FakeVideo:
        def generate(self, prompt, refs, **kw):
            made.append(kw["first_frame"].name)
            if len(made) == 2:
                raise RuntimeError("connection lost")                           # cut again, mid-run
            return {"webm_bytes": b"webm", "generation_seconds": 1}

    monkeypatch.setattr(h3, "h3_client", lambda *a, **k: FakeVideo())
    args = Namespace(execute=True, seconds=5, server_url="http://gpu.invalid:8002", runner=Path("/none"),
                     steps=12, resolution="768P", seed=900)
    with pytest.raises(RuntimeError):
        h3.render_video(args, data, data["scenes"], out)
    assert made == ["p2_start.png", "p3_start.png"]                             # p1 skipped, p2 redone despite its .part
    assert h3.clip_path(out, "p1", "a").read_bytes() == b"finished"             # never touched
    assert h3.clip_path(out, "p2", "a").read_bytes() == b"webm" and not stale.exists()
    assert not h3.clip_path(out, "p3", "a").exists()                            # the failed one left no half clip
    made.clear()
    h3.render_video(args, data, data["scenes"], out)                            # resume: only p3 is left
    assert made == ["p3_start.png"] and "Keeping rendered clip" in capsys.readouterr().out


def test_realistic_look_switches_the_wording_and_illustrated_is_unchanged(data):
    illustrated = {**data, "scenes": data["scenes"]}
    realistic = {**data, "look": "realistic"}
    scene = data["scenes"][0]
    for phase in ("start", "middle", "end"):
        if scene.get(phase):
            assert "flat educational illustration" in h3.image_prompt(illustrated, scene, phase)
            assert "photorealistic frame" in h3.image_prompt(realistic, scene, phase)
            assert "flat educational illustration" not in h3.image_prompt(realistic, scene, phase)
    assert "photographic" in h3.sheet_prompt(realistic) and "illustrator" not in h3.sheet_prompt(realistic)
    assert "illustrator" in h3.sheet_prompt(illustrated)
    assert "realistic video shot" in h3.video_prompt(realistic, scene, "a")
    assert "animated educational illustration" in h3.video_prompt(illustrated, scene, "a")
    assert h3.ART_RULES == h3.LOOK_TEXT["illustrated"]["art_rules"]


def test_unknown_look_is_rejected(tmp_path, data):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({**data, "look": "cartoonish"}))
    with pytest.raises(ValueError, match="look"):
        h3.load_manifest(path)

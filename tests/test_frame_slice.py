"""
Frame slice API — project storage, status-from-disk, containment, and the free
preview path through the real bench script. No network, key, GPU or ffmpeg:
every stage is called without execute.
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app import frame_slice


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(frame_slice, "FS_ROOT", tmp_path)
    import main
    return TestClient(main.app)


def _manifest():
    return json.loads(frame_slice.EXAMPLE_MANIFEST.read_text(encoding="utf-8"))


def _create(client) -> str:
    r = client.post("/frame-slice/projects", json=_manifest())
    assert r.status_code == 200, r.text
    return r.json()["project_id"]


def test_landing_offers_the_three_modes(client):
    html = client.get("/").text
    for href in ("/pdf-review/", "/studio/", "/frame-slice/"):
        assert f'href="{href}"' in html


def test_ui_is_served_and_unknown_assets_404(client):
    assert client.get("/frame-slice/").status_code == 200
    assert client.get("/frame-slice/ui/app.js").status_code == 200
    assert client.get("/frame-slice/ui/secret.py").status_code == 404


def test_invalid_storyboard_is_rejected_and_not_kept(client, tmp_path):
    bad = _manifest()
    bad["scenes"][0].pop("middle")
    r = client.post("/frame-slice/projects", json=bad)
    assert r.status_code == 422 and "middle" in r.json()["detail"]
    assert list(tmp_path.iterdir()) == []


def test_status_is_derived_from_files(client, tmp_path):
    pid = _create(client)
    st = client.get(f"/frame-slice/projects/{pid}").json()["status"]
    assert st["frames_done"] == 0 and st["clips_done"] == 0 and not st["final"]
    images = tmp_path / pid / "images"
    images.mkdir()
    for phase in ("start", "middle", "end"):
        (images / f"scene01_{phase}.png").write_bytes(b"png")
    st = client.get(f"/frame-slice/projects/{pid}").json()["status"]
    assert st["frames_done"] == 1 and st["scenes"][0]["frames"]["end"]
    assert client.get(f"/frame-slice/files/{pid}/images/scene01_end.png").status_code == 200


def test_files_are_contained(client, tmp_path):
    pid = _create(client)
    (tmp_path / "outside.png").write_bytes(b"x")
    assert client.get(f"/frame-slice/files/{pid}/..%2Foutside.png").status_code in (400, 404)
    assert client.get(f"/frame-slice/files/{pid}/manifest.json").status_code == 404   # type not served
    assert client.get("/frame-slice/projects/not_an_id").status_code == 422
    assert client.get("/frame-slice/projects/fs_00000000").status_code == 404


def test_frames_preview_lists_the_plan_without_spending(client, tmp_path):
    pid = _create(client)
    r = client.post(f"/frame-slice/projects/{pid}/frames", json={})
    assert r.status_code == 200
    assert r.json()["log"].count("Image plan:") == 6 and "Preview only" in r.json()["log"]
    assert not (tmp_path / pid / "images").exists()


def test_execute_is_refused_when_the_machine_cannot_run_it(client, monkeypatch):
    monkeypatch.setattr(frame_slice, "_capabilities",
                        lambda: {"image_api_key": False, "gpu_render": False, "ffmpeg": False})
    pid = _create(client)
    for stage in ("frames", "render"):
        assert client.post(f"/frame-slice/projects/{pid}/{stage}", json={"execute": True}).status_code == 503
    assert client.post(f"/frame-slice/projects/{pid}/assemble", data={"execute": "true"}).status_code == 503


def test_minimax_frame_engine_needs_comfyui_and_reaches_the_stage(client, monkeypatch):
    caps = {"image_api_key": True, "minimax_image": False, "gpu_render": False, "ffmpeg": False}
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: caps)
    pid = _create(client)
    url = f"/frame-slice/projects/{pid}/frames"
    assert client.post(url, json={"execute": True, "frame_engine": "dall-e"}).status_code == 422
    r = client.post(url, json={"execute": True, "frame_engine": "gpt_minimax"})
    assert r.status_code == 503 and "ComfyUI" in r.json()["detail"]
    seen = []
    monkeypatch.setattr(frame_slice, "_run_stage", lambda pid_, d, stage, args: seen.append(args) or {"stage": stage, "log": ""})
    caps["minimax_image"] = True
    assert client.post(url, json={"execute": True, "frame_engine": "gpt_minimax", "minimax_enhance": False}).status_code == 200
    assert client.post(url, json={}).status_code == 200
    assert seen[0][seen[0].index("--frame-engine") + 1] == "gpt_minimax" and "--no-minimax-enhance" in seen[0]
    assert seen[1][seen[1].index("--frame-engine") + 1] == "gpt" and "--minimax-enhance" in seen[1]


def test_render_preview_needs_frames_and_unknown_scene_is_422(client):
    pid = _create(client)
    r = client.post(f"/frame-slice/projects/{pid}/render", json={})
    assert r.status_code == 422 and "Missing approved frames" in r.json()["detail"]
    r = client.post(f"/frame-slice/projects/{pid}/frames", json={"scene": ["nope"]})
    assert r.status_code == 422 and "Unknown scene" in r.json()["detail"]


def test_one_stage_at_a_time(client):
    pid = _create(client)
    frame_slice._running[pid] = "render"
    try:
        assert client.post(f"/frame-slice/projects/{pid}/frames", json={}).status_code == 409
    finally:
        frame_slice._running.pop(pid, None)


def test_render_preview_uses_the_configured_server_not_sd_cli(client, tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMAX_H3_FL2VA_URL", "http://gpu.invalid:8002")
    pid = _create(client)
    images = tmp_path / pid / "images"
    images.mkdir()
    for sid in ("scene01", "scene02"):
        for phase in ("start", "middle", "end"):
            (images / f"{sid}_{phase}.png").write_bytes(b"png")
    r = client.post(f"/frame-slice/projects/{pid}/render", json={})
    assert r.status_code == 200
    log = r.json()["log"]
    assert log.count("via http://gpu.invalid:8002") == 4 and "768P resolution, steps 12" in log
    assert "sd-cli" not in log and "Preview only" in log
    assert (tmp_path / pid / "prompts" / "scene01_a.txt").is_file()


def test_capabilities_survive_an_unreadable_model_path(client, monkeypatch):
    """Regression: a model folder this user cannot enter made .is_file() raise
    PermissionError and crashed every project and defaults request."""
    def denied(*a, **k):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(type(frame_slice.h3.DEFAULT_MODEL), "is_file", denied)
    monkeypatch.setattr(frame_slice, "_h3_server_reachable", lambda: False)
    caps = client.get("/frame-slice/defaults").json()["capabilities"]
    assert caps["gpu_render"] is False


def _sheet_manifest():
    return json.loads(frame_slice.SHEET_EXAMPLE_MANIFEST.read_text(encoding="utf-8"))


def test_sheet_project_status_and_preview(client, tmp_path):
    r = client.post("/frame-slice/projects", json=_sheet_manifest())
    assert r.status_code == 200, r.text
    pid = r.json()["project_id"]
    assert client.get(f"/frame-slice/projects/{pid}").json()["status"]["sheet"] == {"configured": True, "exists": False, "cost_usd": None}
    log = client.post(f"/frame-slice/projects/{pid}/sheet", json={}).json()["log"]
    assert "style sheet" in log and "Preview only" in log
    images = tmp_path / pid / "images"
    images.mkdir()
    (images / "style_sheet.png").write_bytes(b"png")
    assert client.get(f"/frame-slice/projects/{pid}").json()["status"]["sheet"]["exists"]
    assert client.get(f"/frame-slice/files/{pid}/images/style_sheet.png").status_code == 200


def test_plain_project_has_no_sheet_stage(client):
    pid = _create(client)
    assert client.get(f"/frame-slice/projects/{pid}").json()["status"]["sheet"]["configured"] is False
    assert client.post(f"/frame-slice/projects/{pid}/sheet", json={}).status_code == 409


def test_invalid_sheet_is_a_422(client):
    bad = _sheet_manifest()
    bad["sheet"] = {"props": [""]}
    assert client.post("/frame-slice/projects", json=bad).status_code == 422


def test_sheet_cannot_be_replaced_once_frames_exist(client, tmp_path, monkeypatch):
    monkeypatch.setattr(frame_slice, "_capabilities",
                        lambda: {"image_api_key": True, "gpu_render": False, "ffmpeg": False})
    pid = client.post("/frame-slice/projects", json=_sheet_manifest()).json()["project_id"]
    images = tmp_path / pid / "images"
    images.mkdir()
    (images / "style_sheet.png").write_bytes(b"png")
    (images / "scene01_start.png").write_bytes(b"png")
    r = client.post(f"/frame-slice/projects/{pid}/sheet", json={"execute": True, "replace": True})
    assert r.status_code == 409 and (images / "style_sheet.png").exists()


# ------------------------------------------------------------- your own frames
def _pair_manifest(**scene):
    return {"scenes": [{"id": "shot01", "shape": "pair", "upload": ["start", "end"],
                        "video_prompt_a": "The mascot walks right.", **scene}]}


def _png(color=(10, 120, 130), size=(64, 36)):
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_pair_project_needs_no_style_and_has_one_clip(client):
    r = client.post("/frame-slice/projects", json=_pair_manifest())
    assert r.status_code == 200, r.text
    st = client.get(f"/frame-slice/projects/{r.json()['project_id']}").json()["status"]
    assert list(st["scenes"][0]["frames"]) == ["start", "end"] and list(st["scenes"][0]["clips"]) == ["a"]


@pytest.mark.parametrize("scene", [
    {"upload": ["start"]},                       # a pair is for your own frames: both required
    {"video_prompt_a": ""},                      # blank custom prompt
    {"upload": ["start", "middle", "end"]},      # a pair has no middle
])
def test_bad_pair_is_rejected(client, scene):
    assert client.post("/frame-slice/projects", json=_pair_manifest(**scene)).status_code == 422


def test_style_is_required_when_the_template_prompt_is_used(client):
    body = {"scenes": [{"id": "s1", "start": "a", "middle": "b", "end": "c",
                        "motion_a": "x", "motion_b": "y"}]}
    assert client.post("/frame-slice/projects", json=body).status_code == 422


def test_uploaded_frames_unlock_a_generated_scene_without_descriptions(client):
    body = {"scenes": [{"id": "s1", "upload": ["start", "middle", "end"],
                        "video_prompt_a": "A", "video_prompt_b": "B"}]}
    assert client.post("/frame-slice/projects", json=body).status_code == 200


def test_upload_frame_converts_to_png_and_checks_scene_and_type(client, tmp_path):
    pid = client.post("/frame-slice/projects", json=_pair_manifest()).json()["project_id"]
    url = f"/frame-slice/projects/{pid}/frames"
    ok = client.post(f"{url}/shot01/start", files={"file": ("a.jpg", _png(), "image/jpeg")})
    assert ok.status_code == 200 and ok.json()["status"]["scenes"][0]["frames"]["start"]
    assert (tmp_path / pid / "images" / "shot01_start.png").read_bytes()[:4] == b"\x89PNG"
    assert client.post(f"{url}/shot01/middle", files={"file": ("a.png", _png())}).status_code == 422
    assert client.post(f"{url}/nope/start", files={"file": ("a.png", _png())}).status_code == 404
    assert client.post(f"{url}/shot01/end", files={"file": ("a.txt", b"x")}).status_code == 422
    assert client.post(f"{url}/shot01/end", files={"file": ("a.png", b"not an image")}).status_code == 422


def test_render_preview_for_a_pair_uses_the_users_prompt_verbatim(client, tmp_path, monkeypatch):
    monkeypatch.setenv("MINIMAX_H3_FL2VA_URL", "http://gpu.invalid:8002")
    pid = client.post("/frame-slice/projects", json=_pair_manifest()).json()["project_id"]
    for phase in ("start", "end"):
        client.post(f"/frame-slice/projects/{pid}/frames/shot01/{phase}", files={"file": ("a.png", _png())})
    r = client.post(f"/frame-slice/projects/{pid}/render", json={})
    assert r.status_code == 200 and r.json()["log"].count("via http://gpu.invalid:8002") == 1
    assert (tmp_path / pid / "prompts" / "shot01_a.txt").read_text() == "The mascot walks right."
    assert not (tmp_path / pid / "prompts" / "shot01_b.txt").exists()


def test_frames_stage_never_calls_the_api_for_uploaded_frames(client):
    pid = client.post("/frame-slice/projects", json=_pair_manifest()).json()["project_id"]
    log = client.post(f"/frame-slice/projects/{pid}/frames", json={}).json()["log"]
    assert "Waiting for your upload" in log and "Image plan" not in log


def test_update_project_changes_the_prompt_and_keeps_files(client, tmp_path):
    pid = client.post("/frame-slice/projects", json=_pair_manifest()).json()["project_id"]
    client.post(f"/frame-slice/projects/{pid}/frames/shot01/start", files={"file": ("a.png", _png())})
    r = client.put(f"/frame-slice/projects/{pid}", json=_pair_manifest(video_prompt_a="New prompt."))
    assert r.status_code == 200 and r.json()["manifest"]["scenes"][0]["video_prompt_a"] == "New prompt."
    assert r.json()["status"]["scenes"][0]["frames"]["start"]
    bad = client.put(f"/frame-slice/projects/{pid}", json=_pair_manifest(upload=["start"]))
    assert bad.status_code == 422
    assert client.get(f"/frame-slice/projects/{pid}").json()["manifest"]["scenes"][0]["video_prompt_a"] == "New prompt."
    assert not (tmp_path / pid / "manifest.candidate.json").exists()


def test_render_replace_deletes_clips_only_when_executing(client, tmp_path, monkeypatch):
    monkeypatch.setattr(frame_slice, "_capabilities",
                        lambda: {"image_api_key": True, "gpu_render": True, "ffmpeg": True})
    monkeypatch.setenv("MINIMAX_H3_FL2VA_URL", "http://gpu.invalid:8002")
    pid = client.post("/frame-slice/projects", json=_pair_manifest()).json()["project_id"]
    for phase in ("start", "end"):
        client.post(f"/frame-slice/projects/{pid}/frames/shot01/{phase}", files={"file": ("a.png", _png())})
    clip = tmp_path / pid / "clips" / "shot01_a.webm"
    clip.parent.mkdir()
    clip.write_bytes(b"old")
    client.post(f"/frame-slice/projects/{pid}/render", json={"replace": True})       # preview
    assert clip.exists()


def test_frames_replace_deletes_frames_only_when_executing(client, tmp_path, monkeypatch):
    monkeypatch.setattr(frame_slice, "_capabilities",
                        lambda: {"image_api_key": True, "gpu_render": True, "ffmpeg": True})
    monkeypatch.setattr(frame_slice, "_run_stage", lambda *a, **k: {"log": "ran"})
    pid = client.post("/frame-slice/projects", json=_pair_manifest()).json()["project_id"]
    frame = tmp_path / pid / "images" / "shot01_start.png"
    for phase in ("start", "end"):
        client.post(f"/frame-slice/projects/{pid}/frames/shot01/{phase}", files={"file": ("a.png", _png())})
    assert frame.exists()
    client.post(f"/frame-slice/projects/{pid}/frames", json={"replace": True})       # preview
    assert frame.exists()
    assert client.post(f"/frame-slice/projects/{pid}/frames", json={"replace": True, "execute": True}).status_code == 200
    assert not frame.exists()


def test_render_resolution_reaches_the_script(client, monkeypatch):
    monkeypatch.setenv("MINIMAX_H3_FL2VA_URL", "http://gpu.invalid:8002")
    pid = client.post("/frame-slice/projects", json=_pair_manifest()).json()["project_id"]
    for phase in ("start", "end"):
        client.post(f"/frame-slice/projects/{pid}/frames/shot01/{phase}", files={"file": ("a.png", _png())})
    log = client.post(f"/frame-slice/projects/{pid}/render", json={"resolution": "768P", "steps": 12}).json()["log"]
    assert "768P resolution, steps 12" in log
    assert client.post(f"/frame-slice/projects/{pid}/render", json={"resolution": "big"}).status_code == 422


def _first_scene(client, pid):
    return client.get(f"/frame-slice/projects/{pid}").json()["manifest"]["scenes"][0]["id"]


def test_project_lists_the_prompt_of_every_generated_frame(client):
    pid = _create(client)
    prompts = client.get(f"/frame-slice/projects/{pid}").json()["frame_prompts"]
    row = prompts[_first_scene(client, pid)]
    assert "edit" not in row["start"] and row["start"]["prompt"]
    assert row["middle"]["edit"] and row["end"]["edit"]          # what MiniMax is told
    assert row["middle"]["prompt"] != row["middle"]["edit"]      # the full GPT prompt is shown apart
    assert row["middle"]["minimax"] is None and "minimax" not in row["start"]   # nothing written for MiniMax yet


def test_the_prompt_minimax_was_given_is_listed_and_can_be_written_before_drawing(client, tmp_path, monkeypatch):
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: {"image_api_key": True, "minimax_image": True})
    pid = _create(client)
    sid = _first_scene(client, pid)
    url = f"/frame-slice/projects/{pid}/frames/{sid}/middle/minimax-prompt"
    assert client.post(url, json={}).status_code == 409                          # the start frame it is written from is missing
    (tmp_path / pid / "images").mkdir(exist_ok=True)
    (tmp_path / pid / "images" / f"{sid}_start.png").write_bytes(_png())
    seen = []

    class Writer:
        def write_prompt(self, instruction, source, target):
            seen.append((instruction, source.name))
            return "Edit <Picture 1>: <Subject 1> waves."
    monkeypatch.setattr(frame_slice.h3, "make_minimax_frames", lambda *a: Writer())
    r = client.post(url, json={})
    assert r.status_code == 200 and r.json()["prompt"] == "Edit <Picture 1>: <Subject 1> waves."
    assert seen[0][1] == f"{sid}_start.png" and "Keep everything else" in seen[0][0]
    row = client.get(f"/frame-slice/projects/{pid}").json()["frame_prompts"][sid]
    assert row["middle"]["minimax"] == "Edit <Picture 1>: <Subject 1> waves." and row["end"]["minimax"] is None
    assert client.post(url.replace("middle", "start"), json={}).status_code == 422   # a GPT frame has none


def test_regenerate_frame_picks_the_engine_by_phase_and_draws_only_that_frame(client, monkeypatch):
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: {"image_api_key": True, "minimax_image": True})
    seen = []
    monkeypatch.setattr(frame_slice, "_run_stage", lambda pid_, d, stage, args: seen.append(args) or {"stage": stage, "log": ""})
    pid = _create(client)
    sid = _first_scene(client, pid)
    url = f"/frame-slice/projects/{pid}/frames/{sid}"
    for phase in ("start", "middle", "end"):
        assert client.post(f"{url}/{phase}/regenerate", json={}).status_code == 200
    engines = [a[a.index("--frame-engine") + 1] for a in seen]
    assert engines == ["gpt", "gpt_minimax", "gpt_minimax"]
    assert [a[a.index("--phase") + 1] for a in seen] == ["start", "middle", "end"] and "--execute" in seen[0]
    assert client.post(f"{url}/nope/regenerate", json={}).status_code == 422


def test_regenerate_frame_keeps_the_old_frame_when_the_new_one_fails(client, tmp_path, monkeypatch):
    from fastapi import HTTPException
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: {"image_api_key": True, "minimax_image": True})
    pid = _create(client)
    sid = _first_scene(client, pid)
    target = frame_slice.h3.frame_path(tmp_path / pid, sid, "middle")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"old")

    def fail(*_a):
        assert not target.exists()                 # the old frame is out of the way while drawing
        raise HTTPException(422, "boom")
    monkeypatch.setattr(frame_slice, "_run_stage", fail)
    assert client.post(f"/frame-slice/projects/{pid}/frames/{sid}/middle/regenerate", json={}).status_code == 422
    assert target.read_bytes() == b"old" and not target.with_suffix(".prev.png").exists()


def test_regenerate_frame_refuses_your_own_upload_and_needs_minimax_for_edits(client, monkeypatch):
    pid = client.post("/frame-slice/projects", json=_pair_manifest()).json()["project_id"]
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: {"image_api_key": True, "minimax_image": False})
    assert client.post(f"/frame-slice/projects/{pid}/frames/shot01/start/regenerate", json={}).status_code == 422
    pid = _create(client)
    sid = _first_scene(client, pid)
    r = client.post(f"/frame-slice/projects/{pid}/frames/{sid}/end/regenerate", json={})
    assert r.status_code == 503 and "ComfyUI" in r.json()["detail"]


def test_regenerate_frame_sends_your_own_prompt_only_when_you_wrote_one(client, monkeypatch):
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: {"image_api_key": True, "minimax_image": True})
    seen = []
    monkeypatch.setattr(frame_slice, "_run_stage", lambda pid_, d, stage, args: seen.append(args) or {"stage": stage, "log": ""})
    pid = _create(client)
    url = f"/frame-slice/projects/{pid}/frames/{_first_scene(client, pid)}/middle/regenerate"
    assert client.post(url, json={}).status_code == 200
    assert client.post(url, json={"prompt": "   "}).status_code == 200
    assert client.post(url, json={"prompt": "  Make the lamp brighter.  "}).status_code == 200
    assert client.post(url, json={"prompt": "x" * 8001}).status_code == 422
    assert "--prompt" not in seen[0] and "--prompt" not in seen[1]
    assert seen[2][seen[2].index("--prompt") + 1] == "Make the lamp brighter."


def test_frames_stage_uses_your_prompt_for_the_one_frame_it_names(tmp_path):
    from types import SimpleNamespace
    from bench import h3_three_frame_pipeline as h3
    data = h3.load_manifest(frame_slice.EXAMPLE_MANIFEST)
    scene = data["scenes"][0]
    base = dict(image_model="m", image_size="s", image_quality="low", style_reference=None, execute=True, workers=1, minimax_megapixels=1)
    calls = []

    class Mini:
        def draw(self, instruction, source, target):
            calls.append(instruction)
            target.write_bytes(b"x")
    h3.frame_path(tmp_path, scene["id"], "start").parent.mkdir(parents=True, exist_ok=True)
    h3.frame_path(tmp_path, scene["id"], "start").write_bytes(b"x")
    args = SimpleNamespace(**base, phase="middle", prompt="My own edit.")
    h3.generate_frames(args, data, [scene], tmp_path, client=object(), minimax=Mini())
    assert calls == ["My own edit."] and not h3.frame_path(tmp_path, scene["id"], "end").exists()
    with pytest.raises(ValueError, match="one --scene and a --phase"):
        h3.generate_frames(SimpleNamespace(**base, phase=None, prompt="x"), data, [scene], tmp_path, client=object())


def test_ai_usage_is_priced_by_the_server_and_shown_in_the_project_status(client):
    pid = _create(client)
    assert client.get(f"/frame-slice/projects/{pid}").json()["status"]["ai_cost_usd"] == 0
    r = client.post(f"/frame-slice/projects/{pid}/ai-usage", json={"usage": [
        {"stage": "script", "model": "gpt-5.5", "input_tokens": 1000, "output_tokens": 200, "cost_usd": 0},
        {"stage": "lines", "model": "gpt-5.5", "input_tokens": 2000, "output_tokens": 0}]})
    st = r.json()["status"]
    assert st["ai_cost_by_stage"] == {"script": 0.011, "lines": 0.01} and st["ai_cost_usd"] == 0.021
    bad = {"stage": "nope", "model": "gpt-5.5", "input_tokens": 1, "output_tokens": 1}
    assert client.post(f"/frame-slice/projects/{pid}/ai-usage", json={"usage": [bad]}).status_code == 422


def test_minimax_settings_are_validated_and_reach_the_stage(client, monkeypatch):
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: {"image_api_key": True, "minimax_image": True})
    seen = []
    monkeypatch.setattr(frame_slice, "_run_stage", lambda pid_, d, stage, args: seen.append(args) or {"stage": stage, "log": ""})
    pid = _create(client)
    sid = _first_scene(client, pid)
    urls = [f"/frame-slice/projects/{pid}/frames", f"/frame-slice/projects/{pid}/frames/{sid}/middle/regenerate"]
    for url in urls:
        for bad in ({"minimax_megapixels": 2}, {"minimax_steps": 0}, {"minimax_cfg": 25}, {"minimax_seed": -1}):
            assert client.post(url, json=bad).status_code == 422, (url, bad)
        r = client.post(url, json={"minimax_megapixels": 4, "minimax_steps": 8, "minimax_cfg": 1.5, "minimax_seed": 42})
        assert r.status_code == 200, r.text
    for args in seen:
        flag = lambda name: args[args.index(name) + 1]
        assert (flag("--minimax-megapixels"), flag("--minimax-steps"), flag("--minimax-cfg"), flag("--minimax-seed")) == ("4", "8", "1.5", "42")
    client.post(urls[0], json={})
    assert seen[-1][seen[-1].index("--minimax-steps") + 1] == "6" and seen[-1][seen[-1].index("--minimax-cfg") + 1] == "1.0"   # the official recipe


def test_edit_start_frame_attaches_the_current_picture_and_only_your_change(client, tmp_path, monkeypatch):
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: {"image_api_key": True, "minimax_image": False})
    seen = []
    monkeypatch.setattr(frame_slice, "_run_stage", lambda pid_, d, stage, args: seen.append(args) or {"stage": stage, "log": ""})
    pid = _create(client)
    sid = _first_scene(client, pid)
    url = f"/frame-slice/projects/{pid}/frames/{sid}/start/edit"
    assert client.post(url, json={"instruction": "Make the jacket blue."}).status_code == 409      # nothing to edit yet
    start = frame_slice.h3.frame_path(tmp_path / pid, sid, "start")
    start.parent.mkdir(parents=True, exist_ok=True)
    start.write_bytes(b"old")
    assert client.post(url, json={"instruction": ""}).status_code == 422
    assert client.post(url, json={"instruction": "  Make the jacket blue.  "}).status_code == 200
    args = seen[0]
    assert args[args.index("--prompt") + 1] == "Make the jacket blue." and args[args.index("--phase") + 1] == "start"
    assert args[args.index("--edit-from") + 1].endswith("_start.prev.png") and "--frame-engine" not in args


def test_edit_start_frame_keeps_the_old_picture_when_it_fails(client, tmp_path, monkeypatch):
    from fastapi import HTTPException
    monkeypatch.setattr(frame_slice, "_capabilities", lambda: {"image_api_key": True, "minimax_image": False})
    pid = _create(client)
    sid = _first_scene(client, pid)
    start = frame_slice.h3.frame_path(tmp_path / pid, sid, "start")
    start.parent.mkdir(parents=True, exist_ok=True)
    start.write_bytes(b"old")

    def fail(*_a):
        raise HTTPException(422, "boom")
    monkeypatch.setattr(frame_slice, "_run_stage", fail)
    assert client.post(f"/frame-slice/projects/{pid}/frames/{sid}/start/edit", json={"instruction": "x"}).status_code == 422
    assert start.read_bytes() == b"old" and not start.with_suffix(".prev.png").exists()
    pair = client.post("/frame-slice/projects", json=_pair_manifest()).json()["project_id"]
    assert client.post(f"/frame-slice/projects/{pair}/frames/shot01/start/edit", json={"instruction": "x"}).status_code == 422


def test_frames_stage_edits_the_attached_picture_with_only_the_change(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from bench import h3_three_frame_pipeline as h3
    data = h3.load_manifest(frame_slice.EXAMPLE_MANIFEST)
    scene = data["scenes"][0]
    old = tmp_path / "old.png"
    old.write_bytes(b"old")
    calls = []
    monkeypatch.setattr(h3, "call_image_api", lambda client, args, prompt, refs, target, out: calls.append((prompt, refs)))
    base = dict(image_model="m", image_size="s", image_quality="low", style_reference=None, execute=True, workers=1, phase="start")
    args = SimpleNamespace(**base, prompt="Make the jacket blue.", edit_from=old)
    h3.generate_frames(args, data, [scene], tmp_path, client=object())
    assert calls[0][1] == [old] and "Requested change: Make the jacket blue." in calls[0][0] and "Image 1" in calls[0][0]
    with pytest.raises(ValueError, match="edits one start frame"):
        h3.generate_frames(SimpleNamespace(**{**base, "phase": "middle"}, prompt="x", edit_from=old), data, [scene], tmp_path, client=object())


def test_edit_start_frame_puts_the_presenter_bubble_back_after_the_edit(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from bench import h3_three_frame_pipeline as h3
    data = h3.load_manifest(frame_slice.EXAMPLE_MANIFEST)
    data = {**data, "look": "slides", "library": {"Ava": "x"}, "scenes": [{**data["scenes"][0], "id": "anchor"}, *data["scenes"][1:]]}
    scene = data["scenes"][1]
    old = tmp_path / "old.png"
    old.write_bytes(b"old")
    h3.frame_path(tmp_path, "anchor", "start").parent.mkdir(parents=True, exist_ok=True)
    h3.frame_path(tmp_path, "anchor", "start").write_bytes(b"anchor")
    prompts, pasted = [], []
    monkeypatch.setattr(h3, "call_image_api", lambda client, args, prompt, refs, target, out: prompts.append(prompt))
    monkeypatch.setattr(h3, "paste_presenter_bubble", lambda src, target: pasted.append((src.name, target.name)))
    base = dict(image_model="m", image_size="s", image_quality="low", style_reference=None, execute=True, workers=1)
    h3.generate_frames(SimpleNamespace(**base, phase="start", prompt="Move the title.", edit_from=old), data, [scene], tmp_path, client=object())
    assert pasted == [("anchor_start.png", f"{scene['id']}_start.png")] and "do not touch it" in prompts[0]


def test_files_are_revalidated_not_redownloaded_and_status_versions_every_file(client, tmp_path):
    pid = _create(client)
    sid = _first_scene(client, pid)
    start = frame_slice.h3.frame_path(tmp_path / pid, sid, "start")
    start.parent.mkdir(parents=True, exist_ok=True)
    start.write_bytes(_png())
    rel = f"images/{start.name}"
    v1 = client.get(f"/frame-slice/projects/{pid}").json()["status"]["mtimes"][rel]
    first = client.get(f"/frame-slice/files/{pid}/{rel}")
    assert first.status_code == 200 and first.headers["cache-control"] == "no-cache" and first.headers["etag"]
    again = client.get(f"/frame-slice/files/{pid}/{rel}", headers={"If-None-Match": first.headers["etag"]})
    assert again.status_code == 304 and not again.content               # unchanged: no image bytes sent
    import os, time
    os.utime(start, ns=(time.time_ns() + 10**9, time.time_ns() + 10**9))
    assert client.get(f"/frame-slice/projects/{pid}").json()["status"]["mtimes"][rel] != v1   # changed: a new URL

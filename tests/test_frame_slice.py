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
    assert log.count("via http://gpu.invalid:8002") == 4 and "steps server default" in log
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
    assert client.get(f"/frame-slice/projects/{pid}").json()["status"]["sheet"] == {"configured": True, "exists": False}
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

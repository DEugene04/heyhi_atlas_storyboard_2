import io
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from h3_image_studio import enhancer, studio as studio_module
from h3_image_studio.comfy import ComfyError
from h3_image_studio.studio import RequestError, Studio


def png(w=300, h=200, color=(200, 30, 30)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (w, h), color).save(out, "PNG")
    return out.getvalue()


class FakeComfy:
    """Records what the Studio sends and answers like ComfyUI would."""

    def __init__(self, text="", fail=None):
        self.uploads, self.graphs, self.freed, self.text, self.fail = [], [], 0, text, fail

    def upload_image(self, data, filename):
        self.uploads.append(Image.open(io.BytesIO(data)).size)
        return f"up{len(self.uploads)}_{filename}"

    def queue(self, graph):
        self.graphs.append(graph)
        return "pid"

    def wait(self, prompt_id, **_):
        if self.fail:
            raise ComfyError(self.fail)
        return {"outputs": {"result": {"images": [{"filename": "x.png", "subfolder": "", "type": "temp"}]},
                            "text": {"text": [self.text]}}}

    def view(self, filename, subfolder, kind):
        w, h = self.graphs[-1]["conditioning"]["inputs"]["width"], self.graphs[-1]["conditioning"]["inputs"]["height"]
        return png(w, h)

    def free_memory(self):
        self.freed += 1


def wait_done(studio, job_id):
    for _ in range(200):
        job = studio.job(job_id)
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


@pytest.fixture
def make(tmp_path):
    def _make(**kw):
        comfy = FakeComfy(**kw)
        return Studio(comfy, tmp_path), comfy
    return _make


def start(studio, **kw):
    args = dict(mode="text_to_image", prompt="a fox", aspect_ratio="16:9", megapixels=1, steps=6, cfg=1.0, seed=5,
                pictures=[])
    args.update(kw)
    return studio.start(**args)


def test_text_to_image_job_runs_and_saves_files(make, tmp_path):
    studio, comfy = make()
    job = wait_done(studio, start(studio)["id"])
    assert job["status"] == "done" and (job["width"], job["height"]) == (1376, 768)
    assert studio.image_path(job["id"], preview=False).read_bytes()[:4] == b"\x89PNG"
    assert studio.image_path(job["id"], preview=True).suffix == ".webp"
    assert (tmp_path / job["id"] / "meta.json").is_file()
    assert comfy.graphs[0]["sampler"]["inputs"]["seed"] == 5


def test_edit_scales_picture_1_to_the_megapixels_and_keeps_its_shape(make):
    studio, comfy = make()
    job = wait_done(studio, start(studio, mode="edit", prompt="make it blue", megapixels=1,
                                  pictures=[png(3000, 2000), png(500, 500)])["id"])
    assert job["status"] == "done" and job["pictures"] == 1        # picture 2 is not named in the prompt
    assert (job["width"], job["height"]) == comfy.uploads[0] and job["width"] % 32 == 0
    assert abs(job["width"] / job["height"] - 1.5) < 0.02


def test_swap_sends_two_pictures_and_uses_the_lora(make):
    studio, comfy = make()
    job = wait_done(studio, start(studio, mode="swap", prompt="swap the man",
                                  pictures=[png(800, 600), png(400, 400), png(100, 100)])["id"])
    assert job["pictures"] == 2 and len(comfy.uploads) == 2 and "lora" in comfy.graphs[0]


def test_comfy_failure_becomes_a_visible_job_error(make):
    studio, _ = make(fail="out of memory")
    job = wait_done(studio, start(studio)["id"])
    assert job["status"] == "error" and "out of memory" in job["error"]


@pytest.mark.parametrize("kw, message", [
    (dict(prompt="  "), "prompt"),
    (dict(mode="edit"), "at least 1 picture"),
    (dict(mode="swap", pictures=[png()]), "at least 2 pictures"),
    (dict(mode="paint"), "mode"),
    (dict(megapixels=2), "megapixels"),
    (dict(steps=0), "steps"),
    (dict(aspect_ratio="7:3"), "aspect_ratio"),
    (dict(mode="edit", pictures=[b"not an image"]), "not a readable image"),
])
def test_bad_requests_are_refused_before_anything_runs(make, kw, message):
    studio, comfy = make()
    with pytest.raises(RequestError, match=message):
        start(studio, **kw)
    assert comfy.graphs == []


def test_enhance_returns_the_prompt_and_a_known_ratio_and_frees_vram_around_the_llm(make):
    raw = '{"expanded_caption": "A red fox on snow at dusk.", "aspect_ratio": "3:2"}'
    studio, comfy = make(text=raw)
    result = studio.enhance("text_to_image", "fox", enhancer.OFFICIAL, [])
    assert result["prompt"] == "A red fox on snow at dusk." and result["aspect_ratio"] == "3:2"
    assert comfy.freed == 2 and "fox" in comfy.graphs[0]["generate"]["inputs"]["prompt"]


def test_enhance_with_an_unknown_ratio_returns_none(make):
    raw = '{"expanded_caption": "A red fox on snow at dusk.", "aspect_ratio": "5:3"}'
    studio, _ = make(text=raw)
    assert studio.enhance("text_to_image", "fox", enhancer.OFFICIAL, [])["aspect_ratio"] == ""


def test_enhance_downsizes_pictures_for_the_llm(make):
    raw = '{"expanded_caption": "Same photo with a red jacket.", "target_aspect_ratio": "4:3"}'
    studio, comfy = make(text=raw)
    studio.enhance("edit", "red jacket", enhancer.OFFICIAL, [png(4000, 3000)])
    w, h = comfy.uploads[0]
    assert w * h <= 1_100_000


def test_enhance_that_writes_nothing_usable_raises(make):
    studio, _ = make(text="I cannot help")
    with pytest.raises(ComfyError, match="usable prompt"):
        studio.enhance("text_to_image", "fox", enhancer.OFFICIAL, [])


def test_http_api(make, monkeypatch):
    from h3_image_studio import server
    studio, _ = make(text='{"expanded_caption": "A red fox on snow at dusk.", "aspect_ratio": "1:1"}')
    monkeypatch.setattr(server, "studio", studio)
    client = TestClient(server.app)
    r = client.post("/api/generate", data={"mode": "text_to_image", "prompt": "fox", "aspect_ratio": "1:1",
                                           "megapixels": "1", "steps": "6", "cfg": "1.0", "seed": ""})
    assert r.status_code == 200
    job_id = r.json()["id"]
    wait_done(studio, job_id)
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "done"
    assert client.get(f"/api/jobs/{job_id}/image").headers["content-type"] == "image/webp"
    assert client.get(f"/api/jobs/{job_id}/image?size=full").content[:4] == b"\x89PNG"
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs/../../etc/passwd").status_code in (404, 422)
    bad = client.post("/api/generate", data={"mode": "edit", "prompt": "x"})
    assert bad.status_code == 400 and "picture" in bad.json()["detail"]
    r = client.post("/api/enhance", data={"mode": "text_to_image", "prompt": "fox", "style": "official"})
    assert r.json()["prompt"].startswith("A red fox")
    assert client.get("/").status_code == 200

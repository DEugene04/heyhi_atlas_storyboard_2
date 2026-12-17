import io
import json

import pytest
from PIL import Image

from h3_image_studio.engine import Engine, RequestError
from test_studio import FakeComfy, png

ANSWER = json.dumps({"expanded_caption": "Edit <Picture 1>: she lifts a hand.", "aspect_ratio": "16:9"})


def test_edit_prompt_is_what_the_writer_wrote_after_seeing_the_picture():
    comfy = FakeComfy(text=ANSWER)
    prompt = Engine(comfy).edit_prompt(png(1600, 900), "She lifts a hand.")
    assert prompt == "Edit <Picture 1>: she lifts a hand."
    assert "She lifts a hand." in comfy.graphs[0]["generate"]["inputs"]["prompt"] and comfy.freed == 2
    assert len(comfy.graphs) == 1                                               # nothing was rendered


def test_edit_renders_exactly_the_prompt_it_is_given_at_the_picture_shape():
    comfy = FakeComfy()
    result = Engine(comfy).edit(png(1600, 900), "Edit <Picture 1>: she lifts a hand.", megapixels=1, seed=7)
    (render_graph,) = comfy.graphs
    inputs = render_graph["conditioning"]["inputs"]
    assert inputs["prompt"] == "Edit <Picture 1>: she lifts a hand."          # not rewritten again
    assert (inputs["width"], inputs["height"]) == Image.open(io.BytesIO(result)).size
    assert inputs["width"] / inputs["height"] == pytest.approx(16 / 9, rel=0.02)
    assert render_graph["sampler"]["inputs"]["seed"] == 7
    assert "lora" not in render_graph and comfy.freed == 0                      # swap LoRA is for swap only


def test_edit_rejects_bad_requests():
    engine = Engine(FakeComfy())
    with pytest.raises(RequestError):
        engine.edit(png(), "  ")
    with pytest.raises(RequestError):
        engine.edit(png(), "x", megapixels=2)
    with pytest.raises(RequestError):
        engine.edit(b"not an image", "x")
    with pytest.raises(RequestError):
        engine.edit_prompt(png(), "  ")
    with pytest.raises(RequestError):
        engine.edit(png(), "x", steps=0)
    with pytest.raises(RequestError):
        engine.edit(png(), "x", cfg=21)


def test_edit_uses_the_steps_and_cfg_it_is_given():
    comfy = FakeComfy()
    Engine(comfy).edit(png(), "Edit <Picture 1>: x.", steps=12, cfg=2.5, seed=1)
    sampler = comfy.graphs[0]["sampler"]["inputs"]
    assert (sampler["steps"], sampler["cfg"]) == (12, 2.5)

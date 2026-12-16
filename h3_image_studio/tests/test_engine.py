import io
import json

import pytest
from PIL import Image

from h3_image_studio.engine import Engine, RequestError
from test_studio import FakeComfy, png

ANSWER = json.dumps({"expanded_caption": "Edit <Picture 1>: she lifts a hand.", "aspect_ratio": "16:9"})


def test_edit_keeps_the_picture_shape_and_enhances_it_first():
    comfy = FakeComfy(text=ANSWER)
    result = Engine(comfy).edit(png(1600, 900), "She lifts a hand.", megapixels=1, seed=7)
    enhance_graph, render_graph = comfy.graphs
    assert "She lifts a hand." in enhance_graph["generate"]["inputs"]["prompt"]    # the writer is given the instruction
    inputs = render_graph["conditioning"]["inputs"]
    assert inputs["prompt"] == "Edit <Picture 1>: she lifts a hand."          # the writer's prompt, not the instruction
    assert (inputs["width"], inputs["height"]) == Image.open(io.BytesIO(result)).size
    assert inputs["width"] / inputs["height"] == pytest.approx(16 / 9, rel=0.02)
    assert render_graph["sampler"]["inputs"]["seed"] == 7
    assert "lora" not in render_graph                                           # the swap LoRA is for swap only
    assert comfy.freed == 2                                                     # the LLM was loaded around the writer


def test_edit_without_enhancing_sends_the_instruction_as_it_is():
    comfy = FakeComfy()
    Engine(comfy).edit(png(), "She lifts a hand.", enhance=False)
    assert len(comfy.graphs) == 1 and comfy.freed == 0
    assert comfy.graphs[0]["conditioning"]["inputs"]["prompt"] == "She lifts a hand."


def test_edit_rejects_bad_requests():
    engine = Engine(FakeComfy())
    with pytest.raises(RequestError):
        engine.edit(png(), "  ", enhance=False)
    with pytest.raises(RequestError):
        engine.edit(png(), "x", megapixels=2, enhance=False)
    with pytest.raises(RequestError):
        engine.edit(b"not an image", "x", enhance=False)

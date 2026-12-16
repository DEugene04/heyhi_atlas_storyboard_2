"""The frame engine choice of the frames stage: GPT for every frame, or GPT for the start frame and MiniMax H3-Image
for the middle and end frames (edits of the frame before)."""
from __future__ import annotations

import pytest

from bench import h3_three_frame_pipeline as h3
from tests.test_h3_sheet_pipeline import FakeClient, _args
from tests.test_frame_slice_library import _data, _manifest


class FakeEngine:
    def __init__(self):
        self.calls = []

    def edit(self, picture, instruction, *, megapixels, seed, enhance):
        self.calls.append((picture, instruction, megapixels, seed, enhance))
        return b"minimax:" + instruction.encode()[:20]


def _minimax(**kw):
    engine = FakeEngine()
    return h3.MinimaxFrames(engine, **{"megapixels": 1, "seed": 5, "enhance": True, **kw}), engine


def test_default_engine_draws_every_frame_on_gpt(tmp_path):
    client = FakeClient()
    h3.generate_frames(_args(), _manifest(tmp_path, _data(library={})), [h3.selected_scenes(_data(library={}), [])[0]],
                       tmp_path, client)
    assert [kind for kind, _, _ in client.images.calls] == ["generate", "edit", "edit"]


def test_minimax_draws_the_middle_and_end_frames_as_edits_of_the_frame_before(tmp_path):
    data = _manifest(tmp_path, _data(library={}))
    client, (minimax, engine) = FakeClient(), _minimax()
    h3.generate_frames(_args(), data, data["scenes"], tmp_path, client, minimax)
    assert [kind for kind, _, _ in client.images.calls] == ["generate"]       # only the start frame is paid on OpenAI
    assert len(engine.calls) == 2
    (first, middle_text, mp, seed, enhance), (second, end_text, *_rest) = engine.calls
    assert first == b"png" and (mp, seed, enhance) == (1, 5, True)             # the middle edits the start frame
    assert second.startswith(b"minimax:")                                      # the end edits the middle MiniMax made
    assert "lifts a hand" in middle_text and "nods" in end_text and "photoreal" in end_text
    assert h3.frame_path(tmp_path, "scene1_shot1", "end").read_bytes().startswith(b"minimax:")


def test_minimax_leaves_uploaded_and_existing_frames_alone(tmp_path):
    data = _manifest(tmp_path, _data(library={}))
    mid = h3.frame_path(tmp_path, "scene1_shot1", "middle")
    mid.parent.mkdir(parents=True)
    mid.write_bytes(b"approved")
    minimax, engine = _minimax()
    h3.generate_frames(_args(), data, data["scenes"], tmp_path, FakeClient(), minimax)
    assert mid.read_bytes() == b"approved" and len(engine.calls) == 1          # only the end frame was drawn


def test_a_missing_source_frame_is_reported_not_drawn(tmp_path):
    minimax, engine = _minimax()
    with pytest.raises(FileNotFoundError, match="Missing reference"):
        minimax.draw("x", tmp_path / "nope.png", tmp_path / "out.png")
    assert not engine.calls


def test_the_cli_takes_the_engine_and_defaults_to_gpt():
    import argparse
    parser_args = ["frames", "--manifest", "m.json"]
    assert h3.FRAME_ENGINES == ("gpt", "gpt_minimax")
    with pytest.raises(SystemExit):
        h3.main([*parser_args, "--frame-engine", "dall-e"])

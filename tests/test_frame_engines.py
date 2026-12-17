"""The frame engine choice of the frames stage: GPT for every frame, or GPT for the start frame and MiniMax H3-Image
for the middle and end frames (edits of the frame before)."""
from __future__ import annotations

import pytest

from bench import h3_three_frame_pipeline as h3
from tests.test_h3_sheet_pipeline import FakeClient, _args
from tests.test_frame_slice_library import _data, _manifest


class FakeEngine:
    """Writes 'WRITTEN(<instruction>)' as the prompt and draws b'minimax:<prompt>'."""

    def __init__(self):
        self.written, self.drawn = [], []

    def edit_prompt(self, picture, instruction):
        self.written.append((picture, instruction))
        return f"WRITTEN({instruction})"

    def edit(self, picture, prompt, *, megapixels, seed, steps, cfg):
        self.drawn.append((picture, prompt, megapixels, seed, steps, cfg))
        return b"minimax:" + prompt.encode()


def _minimax(**kw):
    engine = FakeEngine()
    return h3.MinimaxFrames(engine, **{"megapixels": 1, "seed": 5, "enhance": True, "steps": 6, "cfg": 1.0, **kw}), engine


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
    assert len(engine.written) == len(engine.drawn) == 2
    (first, middle_text), (second, end_text) = engine.written
    assert first == b"png" and second.startswith(b"minimax:")                  # the end edits the middle MiniMax made
    assert "lifts a hand" in middle_text and "nods" in end_text and "photoreal" in end_text
    assert [d[1] for d in engine.drawn] == [f"WRITTEN({middle_text})", f"WRITTEN({end_text})"]   # drawn with what was written
    assert h3.frame_path(tmp_path, "scene1_shot1", "end").read_bytes().startswith(b"minimax:")


def test_the_prompt_minimax_was_given_is_kept_for_the_ui(tmp_path):
    data = _manifest(tmp_path, _data(library={}))
    minimax, engine = _minimax()
    assert h3.saved_minimax_prompt(tmp_path, "scene1_shot1", "middle") is None
    h3.generate_frames(_args(), data, data["scenes"], tmp_path, FakeClient(), minimax)
    for phase, (_, sent, *_rest) in zip(("middle", "end"), engine.drawn):
        assert h3.saved_minimax_prompt(tmp_path, "scene1_shot1", phase) == sent


def test_your_own_minimax_prompt_is_used_as_it_is_and_not_written_again(tmp_path):
    data = _manifest(tmp_path, _data(library={}))
    start = h3.frame_path(tmp_path, "scene1_shot1", "start")
    start.parent.mkdir(parents=True)
    start.write_bytes(b"start")
    minimax, engine = _minimax()
    args = _args(phase="middle", prompt="Edit <Picture 1>: <Subject 1> waves.")
    h3.generate_frames(args, data, data["scenes"], tmp_path, FakeClient(), minimax)
    assert engine.written == [] and engine.drawn[0][1] == "Edit <Picture 1>: <Subject 1> waves."
    assert h3.saved_minimax_prompt(tmp_path, "scene1_shot1", "middle") == "Edit <Picture 1>: <Subject 1> waves."


def test_with_the_writer_off_the_plain_instruction_is_sent(tmp_path):
    data = _manifest(tmp_path, _data(library={}))
    minimax, engine = _minimax(enhance=False)
    h3.generate_frames(_args(), data, data["scenes"], tmp_path, FakeClient(), minimax)
    assert engine.written == [] and "lifts a hand" in engine.drawn[0][1] and "WRITTEN" not in engine.drawn[0][1]


def test_minimax_leaves_uploaded_and_existing_frames_alone(tmp_path):
    data = _manifest(tmp_path, _data(library={}))
    mid = h3.frame_path(tmp_path, "scene1_shot1", "middle")
    mid.parent.mkdir(parents=True)
    mid.write_bytes(b"approved")
    minimax, engine = _minimax()
    h3.generate_frames(_args(), data, data["scenes"], tmp_path, FakeClient(), minimax)
    assert mid.read_bytes() == b"approved" and len(engine.drawn) == 1          # only the end frame was drawn


def test_a_missing_source_frame_is_reported_not_drawn(tmp_path):
    minimax, engine = _minimax()
    with pytest.raises(FileNotFoundError, match="Missing reference"):
        minimax.draw("x", tmp_path / "nope.png", tmp_path / "out.png")
    with pytest.raises(FileNotFoundError, match="Missing reference"):
        minimax.write_prompt("x", tmp_path / "nope.png", tmp_path / "out.png")
    assert not engine.written and not engine.drawn


def test_the_cli_takes_the_engine_and_defaults_to_gpt():
    import argparse
    parser_args = ["frames", "--manifest", "m.json"]
    assert h3.FRAME_ENGINES == ("gpt", "gpt_minimax")
    with pytest.raises(SystemExit):
        h3.main([*parser_args, "--frame-engine", "dall-e"])


def test_the_settings_reach_every_minimax_draw(tmp_path):
    data = _manifest(tmp_path, _data(library={}))
    minimax, engine = _minimax(megapixels=4, seed=77, steps=10, cfg=1.5)
    h3.generate_frames(_args(), data, data["scenes"], tmp_path, FakeClient(), minimax)
    assert [d[2:] for d in engine.drawn] == [(4, 77, 10, 1.5)] * 2

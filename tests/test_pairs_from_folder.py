"""bench/pairs_from_folder.py: a folder of finished start/end frames + prompt files -> a pair storyboard."""
from __future__ import annotations

import json

import pytest

from bench import h3_three_frame_pipeline as h3
from bench import pairs_from_folder as pf


def _folder(tmp_path, ids=("scene1_shot1", "scene1_shot10", "scene1_shot2")):
    (tmp_path / "images").mkdir()
    (tmp_path / "prompt").mkdir()
    for sid in ids:
        for phase in ("start", "end"):
            (tmp_path / "images" / f"{sid}_{phase}.png").write_bytes(b"x")
        (tmp_path / "prompt" / f"{sid}_fl2va.txt").write_text(f"  animate {sid}\n", encoding="utf-8")
    return tmp_path


def test_builds_ordered_pair_shots_with_verbatim_prompts(tmp_path):
    manifest = pf.build(_folder(tmp_path))
    assert [s["id"] for s in manifest["scenes"]] == ["scene1_shot1", "scene1_shot2", "scene1_shot10"]
    assert manifest["scenes"][0]["video_prompt_a"] == "animate scene1_shot1"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    data = h3.load_manifest(tmp_path / "manifest.json")          # valid for the pipeline, no style needed
    assert all(s["shape"] == "pair" for s in data["scenes"])


def test_problems_are_all_reported(tmp_path):
    _folder(tmp_path)
    (tmp_path / "images" / "scene1_shot2_end.png").unlink()
    (tmp_path / "prompt" / "scene1_shot10_fl2va.txt").unlink()
    with pytest.raises(ValueError) as err:
        pf.build(tmp_path)
    assert "scene1_shot2: missing end image" in str(err.value)
    assert "scene1_shot10: expected one prompt file" in str(err.value)

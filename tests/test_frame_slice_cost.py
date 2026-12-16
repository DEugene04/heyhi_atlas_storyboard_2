"""What each gpt-image-2 image in the frame slice pipeline cost: recorded per image file in
cost_log.jsonl by the bench script, and read back per frame by the project status. No network."""
from __future__ import annotations

import base64

from app import costs
from bench import h3_three_frame_pipeline as h3
from tests.test_frame_slice_library import _data
from tests.test_h3_sheet_pipeline import FakeClient, _args

PNG = base64.b64encode(b"png").decode()


class _Usage:
    class input_tokens_details:
        text_tokens, image_tokens = 1000, 2000
    output_tokens = 1000


class _Images:
    def _resp(self, **kw):
        return type("R", (), {"data": [type("D", (), {"b64_json": PNG})()], "usage": _Usage()})()

    generate = edit = _resp


class _Client:
    images = _Images()


def test_each_frame_is_priced_from_its_own_token_usage(tmp_path):
    d = _data(scenes=[{**_data()["scenes"][0], "characters": []}], library={})
    h3.generate_frames(_args(image_model="gpt-image-2"), d, d["scenes"], tmp_path, _Client())
    per_image = costs.cost_by_asset(tmp_path, "L4")
    # 1000 text in * $5/M + 2000 image in * $8/M + 1000 out * $30/M
    assert per_image == {f"scene1_shot1_{p}.png": 0.051 for p in ("start", "middle", "end")}
    assert costs.summarize(tmp_path)["total_usd"] == 0.153


def test_a_response_without_usage_records_nothing_rather_than_a_free_image(tmp_path):
    d = _data(scenes=[{**_data()["scenes"][0], "characters": []}], library={})
    h3.generate_frames(_args(), d, d["scenes"], tmp_path, FakeClient())
    assert costs.load(tmp_path) == []

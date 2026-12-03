"""
Frame slice AI authoring: the four stages with a scripted fake OpenAI client.
No network or key. The model's answers are canned; what is tested is the request
(ids, example, schema), the checks on the answer, the retry, and the merge-ready output.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import frame_slice_ai as ai

BRIEF = {"brief": "Explain how compound interest rewards saving early.", "audience": "new graduates"}
SHEET = {"palette": "cream #F4EDE0", "characters": ["Ava, a young woman"], "props": ["a plant pot"],
         "backgrounds": ["solid yellow with paper texture"]}


class FakeOpenAI:
    """Replies with the queued strings, one per call, and records the requests."""
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append({**kw, "messages": list(kw["messages"])})   # snapshot: the caller keeps appending
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.replies.pop(0)))])


@pytest.fixture
def api(monkeypatch):
    import main
    c = TestClient(main.app)

    def use(*replies):
        fake = FakeOpenAI(*[r if isinstance(r, str) else json.dumps(r) for r in replies])
        monkeypatch.setattr(ai, "_client", lambda: fake)
        return fake
    return c, use


def _chapters(n, k):
    return {"chapters": [{"name": f"c{i}", "shots": [{"title": f"Shot {i}.{j}", "beat": f"Idea {i}.{j}. Shows a coin."}
                                                      for j in range(1, k + 1)]} for i in range(1, n + 1)]}


def test_script_builds_ids_and_titles_from_chapters(api):
    c, use = api
    fake = use(_chapters(2, 3))
    r = c.post("/frame-slice/ai/script", json={**BRIEF, "scenes": 2, "shots_per_scene": 3})
    assert r.status_code == 200, r.text
    scenes = r.json()["scenes"]
    assert [s["id"] for s in scenes] == ["scene1_shot1", "scene1_shot2", "scene1_shot3",
                                         "scene2_shot1", "scene2_shot2", "scene2_shot3"]
    assert scenes[3]["title"] == "S2: Shot 2.1" and scenes[0]["beat"].startswith("Idea 1.1")
    req = fake.calls[0]
    assert req["response_format"]["json_schema"]["strict"] is True
    assert "6 shots, 60 seconds" in req["messages"][1]["content"] and "compound interest" in req["messages"][1]["content"]


def test_wrong_shape_is_sent_back_once_then_accepted(api):
    c, use = api
    fake = use(_chapters(1, 2), _chapters(2, 3))
    r = c.post("/frame-slice/ai/script", json={**BRIEF, "scenes": 2, "shots_per_scene": 3})
    assert r.status_code == 200 and len(r.json()["scenes"]) == 6
    retry = fake.calls[1]["messages"]
    assert retry[-1]["role"] == "user" and "exactly 2 chapters" in retry[-1]["content"]


def test_two_bad_answers_give_502_with_the_problem(api):
    c, use = api
    use(_chapters(1, 1), "not json at all")
    r = c.post("/frame-slice/ai/script", json={**BRIEF, "scenes": 2, "shots_per_scene": 2})
    assert r.status_code == 502 and "unusable" in r.json()["detail"]


def test_no_key_is_503(api, monkeypatch):
    c, _ = api
    monkeypatch.undo()
    monkeypatch.delenv("HEYHI_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    r = c.post("/frame-slice/ai/script", json=BRIEF)
    assert r.status_code == 503 and "API key" in r.json()["detail"]


def test_style_returns_a_valid_sheet_and_sees_the_script(api):
    c, use = api
    fake = use({"style": "Flat collage, no readable text.", "sheet": SHEET})
    shots = [{"id": "scene1_shot1", "title": "S1: x", "beat": "A coin grows."}]
    r = c.post("/frame-slice/ai/style", json={**BRIEF, "shots": shots, "visual_style": "watercolor"})
    assert r.status_code == 200 and r.json()["sheet"] == SHEET
    user = fake.calls[0]["messages"][1]["content"]
    assert "watercolor" in user and "A coin grows." in user and "phishing" in user   # direction, script, worked example


def test_style_with_four_characters_is_retried(api):
    c, use = api
    many = {**SHEET, "characters": ["a", "b", "c", "d"]}
    fake = use({"style": "s", "sheet": many}, {"style": "s", "sheet": SHEET})
    assert c.post("/frame-slice/ai/style", json=BRIEF).status_code == 200
    assert "at most 3 characters" in fake.calls[1]["messages"][-1]["content"]


def _shot(i, **kw):
    return {"id": f"scene1_shot{i}", "title": f"S1: t{i}", "beat": "Idea.", **kw}


def _frame(i, same=True, uses=("Ava", "a plant pot"), start="Yellow background. Ava stands beside a plant pot."):
    return {"id": f"scene1_shot{i}", "uses": list(uses), "start": start,
            "middle": ("Same background. " if same else "") + "Coin lowered.",
            "end": "Same scene. Sprout grows.", "motion_a": "Ava lowers the coin.", "motion_b": "A sprout rises."}


def test_frames_need_a_script_and_a_sheet(api):
    c, use = api
    use()
    body = {**BRIEF, "style": "s", "sheet": SHEET, "shots": [{"id": "scene1_shot1", "title": "t", "beat": ""}]}
    r = c.post("/frame-slice/ai/frames", json=body)
    assert r.status_code == 422 and "script" in r.json()["detail"]
    body = {**BRIEF, "style": "s", "sheet": {"palette": ""}, "shots": [_shot(1)]}
    assert c.post("/frame-slice/ai/frames", json=body).status_code == 422


def test_frames_pass_validation_and_keep_ids_in_order(api):
    c, use = api
    fake = use({"shots": [_frame(1), _frame(2)]})
    body = {**BRIEF, "style": "s", "sheet": SHEET, "shots": [_shot(1), _shot(2)]}
    r = c.post("/frame-slice/ai/frames", json=body)
    assert r.status_code == 200
    assert [s["id"] for s in r.json()["scenes"]] == ["scene1_shot1", "scene1_shot2"]
    assert all("uses" not in s for s in r.json()["scenes"])                  # bookkeeping, not storyboard data
    shot = fake.calls[0]["response_format"]["json_schema"]["schema"]["properties"]["shots"]["items"]
    assert shot["properties"]["uses"]["items"]["enum"] == ["Ava", "a plant pot"]   # only real sheet assets
    assert "- a plant pot" in fake.calls[0]["messages"][1]["content"]


def test_frames_with_wrong_ids_or_a_middle_that_redescribes_are_retried(api):
    c, use = api
    fake = use({"shots": [_frame(2), _frame(1)]}, {"shots": [_frame(1, same=False), _frame(2)]},
               {"shots": [_frame(2), _frame(1)]})
    body = {**BRIEF, "style": "s", "sheet": SHEET, "shots": [_shot(1), _shot(2)]}
    assert c.post("/frame-slice/ai/frames", json=body).status_code == 502   # 3 attempts, all bad
    assert "must begin with 'Same" in fake.calls[2]["messages"][-1]["content"]
    assert "return exactly these ids" in fake.calls[1]["messages"][-1]["content"]


def test_narration_enforces_sentence_length(api):
    c, use = api
    ok = "Early savings have more years to grow on their own."          # 10 words
    long = "This sentence rambles on for far too many words to fit inside five seconds of speech."
    fake = use({"shots": [{"id": "scene1_shot1", "first": long, "second": ok}]},
               {"shots": [{"id": "scene1_shot1", "first": ok, "second": ok}]})
    body = {**BRIEF, "shots": [_shot(1, motion_a="a", motion_b="b")]}
    r = c.post("/frame-slice/ai/narration", json=body)
    assert r.status_code == 200
    assert r.json()["scenes"] == [{"id": "scene1_shot1", "narration_a": ok, "narration_b": ok}]
    assert "first has 16 words" in fake.calls[1]["messages"][-1]["content"]


def test_narration_needs_motion_text(api):
    c, use = api
    use()
    r = c.post("/frame-slice/ai/narration", json={**BRIEF, "shots": [_shot(1)]})
    assert r.status_code == 422 and "motion" in r.json()["detail"]


def test_ai_fields_survive_saving_a_project(api, tmp_path, monkeypatch):
    """beat / narration_a / narration_b ride along in the manifest the pipeline loads."""
    from app import frame_slice
    monkeypatch.setattr(frame_slice, "FS_ROOT", tmp_path)
    c, _ = api
    m = json.loads(frame_slice.EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    m["scenes"][0].update(beat="Idea.", narration_a="One.", narration_b="Two.")
    pid = c.post("/frame-slice/projects", json=m).json()["project_id"]
    sc = c.get(f"/frame-slice/projects/{pid}").json()["manifest"]["scenes"][0]
    assert sc["beat"] == "Idea." and sc["narration_b"] == "Two."


def test_start_frame_must_contain_every_used_asset_in_the_sheets_words(api):
    c, use = api
    paraphrased = _frame(1, start="Yellow background. Ava stands beside a flowerpot.")   # 'a plant pot' reworded
    fake = use({"shots": [paraphrased]}, {"shots": [_frame(1)]})
    body = {**BRIEF, "style": "s", "sheet": SHEET, "shots": [_shot(1)]}
    assert c.post("/frame-slice/ai/frames", json=body).status_code == 200
    assert 'must contain "plant pot" exactly as the sheet words it' in fake.calls[1]["messages"][-1]["content"]


def test_an_asset_that_is_not_in_the_start_frame_cannot_be_used_later(api):
    """The sheet is attached to the start frame only, so a prop first seen in middle/end cannot be matched to it."""
    c, use = api
    late = _frame(1, uses=("Ava", "a plant pot"), start="Yellow background. Ava stands alone.")
    use({"shots": [late]}, {"shots": [late]}, {"shots": [late]})
    body = {**BRIEF, "style": "s", "sheet": SHEET, "shots": [_shot(1)]}
    r = c.post("/frame-slice/ai/frames", json=body)
    assert r.status_code == 502 and "every asset in `uses` has to be in the start frame" in r.json()["detail"]


def test_frames_get_three_attempts(api):
    c, use = api
    bad = _frame(1, uses=())
    fake = use({"shots": [bad]}, {"shots": [bad]}, {"shots": [_frame(1)]})
    body = {**BRIEF, "style": "s", "sheet": SHEET, "shots": [_shot(1)]}
    assert c.post("/frame-slice/ai/frames", json=body).status_code == 200 and len(fake.calls) == 3


def test_sheet_props_must_be_short_and_characters_named(api):
    c, use = api
    wordy = {**SHEET, "props": ["a sprout that grows into a tall tree with golden coin leaves and one hanging coin fruit"],
             "characters": ["a young woman with a bob"]}
    fake = use({"style": "s", "sheet": wordy}, {"style": "s", "sheet": SHEET})
    assert c.post("/frame-slice/ai/style", json=BRIEF).status_code == 200
    msg = fake.calls[1]["messages"][-1]["content"]
    assert "prop is too long" in msg and "character must start with its name" in msg


def test_shipped_worked_example_obeys_its_own_rules():
    ph = ai._asset_phrases(ai._example()["sheet"])
    for shot in ai.FRAMES_EXAMPLE:
        assert 1 <= len(shot["uses"]) <= ai.MAX_ASSETS_PER_SHOT
        for key in shot["uses"]:
            assert ph[key] in ai._norm(shot["start"])
        assert shot["middle"].startswith("Same") and shot["end"].startswith("Same")
    assert all(ai._words(p) <= ai.PROP_WORDS_MAX for p in ai._example()["sheet"]["props"])

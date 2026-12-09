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
from bench import h3_three_frame_pipeline as h3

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


CAST = [{"name": "Ava", "role": "the saver"}, {"name": "Leo", "role": "the late starter"}]


def _chapters(n, k, kinds=None, cast=CAST):
    """A script answer. `kinds` is a list of (kind, speaker) per shot, in order; default all action."""
    kinds = list(kinds or [])
    shots = iter(kinds + [("action", "")] * (n * k))

    def shot(i, j):
        kind, speaker = next(shots)
        return {"title": f"Shot {i}.{j}", "beat": f"Idea {i}.{j}. Shows a coin.", "kind": kind, "speaker": speaker}
    return {"cast": cast, "chapters": [{"name": f"c{i}", "shots": [shot(i, j) for j in range(1, k + 1)]}
                                       for i in range(1, n + 1)]}


def test_script_builds_ids_and_titles_from_chapters(api):
    c, use = api
    fake = use(_chapters(2, 3))
    r = c.post("/frame-slice/ai/script", json={**BRIEF, "scenes": 2, "shots_per_scene": 3})
    assert r.status_code == 200, r.text
    scenes = r.json()["scenes"]
    assert [s["id"] for s in scenes] == ["scene1_shot1", "scene1_shot2", "scene1_shot3",
                                         "scene2_shot1", "scene2_shot2", "scene2_shot3"]
    assert scenes[3]["title"] == "S2: Shot 2.1" and scenes[0]["beat"].startswith("Idea 1.1")
    assert all(s["kind"] == "action" and s["voice"] == "narrator" for s in scenes)
    assert r.json()["cast"] == CAST
    req = fake.calls[0]
    assert req["response_format"]["json_schema"]["strict"] is True
    assert "6 shots of 10 seconds, 60 seconds in total" in req["messages"][1]["content"] and "compound interest" in req["messages"][1]["content"]


def test_wrong_shape_is_sent_back_once_then_accepted(api):
    c, use = api
    fake = use(_chapters(1, 2), _chapters(2, 3))
    r = c.post("/frame-slice/ai/script", json={**BRIEF, "scenes": 2, "shots_per_scene": 3})
    assert r.status_code == 200 and len(r.json()["scenes"]) == 6
    retry = fake.calls[1]["messages"]
    assert retry[-1]["role"] == "user" and "exactly 2 chapters" in retry[-1]["content"]


def test_two_bad_answers_give_502_with_the_problem(api):
    c, use = api
    use(_chapters(1, 1), "not json at all", _chapters(1, 1))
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


OTHER = "Compound growth rewards patience, so begin as early as possible."


def test_lines_enforce_sentence_length(api):
    c, use = api
    ok = "Early savings have more years to grow on their own."          # 10 words
    long = "This sentence rambles on for far too many words to fit inside five seconds of speech."
    fake = use({"shots": [{"id": "scene1_shot1", "first": long, "second": ok}]},
               {"shots": [{"id": "scene1_shot1", "first": ok, "second": OTHER}]})
    body = {**BRIEF, "shots": [_shot(1, motion_a="a", motion_b="b")]}
    r = c.post("/frame-slice/ai/lines", json=body)
    assert r.status_code == 200
    assert r.json()["scenes"] == [{"id": "scene1_shot1", "line_a": ok, "line_b": OTHER}]
    assert "first has 16 words" in fake.calls[1]["messages"][-1]["content"]


def test_lines_need_motion_text(api):
    c, use = api
    use()
    r = c.post("/frame-slice/ai/lines", json={**BRIEF, "shots": [_shot(1)]})
    assert r.status_code == 422 and "motion" in r.json()["detail"]


def test_ai_fields_survive_saving_a_project(api, tmp_path, monkeypatch):
    """beat / kind / voice / line_a / line_b ride along in the manifest the pipeline loads."""
    from app import frame_slice
    monkeypatch.setattr(frame_slice, "FS_ROOT", tmp_path)
    c, _ = api
    m = json.loads(frame_slice.EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    m["scenes"][0].update(beat="Idea.", kind="speaking", voice="Mia", line_a="One.", line_b="Two.")
    pid = c.post("/frame-slice/projects", json=m).json()["project_id"]
    sc = c.get(f"/frame-slice/projects/{pid}").json()["manifest"]["scenes"][0]
    assert sc["beat"] == "Idea." and sc["voice"] == "Mia" and sc["line_b"] == "Two."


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


@pytest.mark.parametrize("look,sheet", [("illustrated", lambda: ai._example()["sheet"]),
                                         ("realistic", lambda: ai.REALISTIC_STYLE_EXAMPLE["sheet"])])
def test_shipped_worked_examples_obey_their_own_rules(look, sheet):
    sheet = sheet()
    ph = ai._asset_phrases(sheet)
    for shot in ai.FRAMES_EXAMPLE[look]:
        assert 1 <= len(shot["uses"]) <= ai.MAX_ASSETS_PER_SHOT
        for key in shot["uses"]:
            assert ph[key] in ai._norm(shot["start"]), (shot["id"], key)
        assert shot["middle"].startswith("Same") and shot["end"].startswith("Same")
        if shot["kind"] == "speaking":
            assert shot["voice"] in shot["uses"]
        h3.validate_scene({k: shot[k] for k in ("id", "start", "middle", "end", "motion_a", "motion_b")})
    assert all(ai._words(p) <= ai.PROP_WORDS_MAX for p in sheet["props"])
    assert len(sheet["characters"]) <= 3


def test_realistic_example_mixes_all_three_shot_kinds():
    assert {s["kind"] for s in ai.FRAMES_EXAMPLE["realistic"]} == {"speaking", "action", "visual"}


# ---------------------------------------------------------------- look and format
def _system(fake):
    return fake.calls[0]["messages"][0]["content"]


def test_look_switches_the_vocabulary_not_the_rules(api):
    c, use = api
    ill = use(_chapters(1, 1))
    c.post("/frame-slice/ai/script", json={**BRIEF, "scenes": 1, "shots_per_scene": 1})
    real = use(_chapters(1, 1))
    c.post("/frame-slice/ai/script", json={**BRIEF, "scenes": 1, "shots_per_scene": 1, "look": "realistic"})
    assert "visual metaphor is welcome" in _system(ill) and "visual metaphor is welcome" not in _system(real)
    assert "real-world footage" in _system(real) and "real-world footage" not in _system(ill)
    for f in (ill, real):                                       # the universal rules are in both
        assert "rigid objects" in _system(f) and "Shot titles are 2 to 5 words" in _system(f)


def test_realistic_style_stage_uses_photographic_wording_and_example(api):
    c, use = api
    fake = use({"style": "Photoreal.", "sheet": SHEET})
    r = c.post("/frame-slice/ai/style", json={**BRIEF, "look": "realistic"})
    assert r.status_code == 200
    system, user = _system(fake), fake.calls[0]["messages"][1]["content"]
    assert "photographic look" in system and "halftone" not in system
    assert "Priya" in user and "photorealistic cinematic" in user and "Vox" not in user
    assert "Priya" not in ai._style_system("illustrated")


def test_realistic_frames_use_the_realistic_example_and_rules(api):
    c, use = api
    fake = use({"shots": [_frame(1)]})
    body = {**BRIEF, "look": "realistic", "style": "s", "sheet": SHEET, "shots": [_shot(1)]}
    assert c.post("/frame-slice/ai/frames", json=body).status_code == 200
    assert "Look: realistic" in _system(fake) and "wall-mounted whiteboard" in fake.calls[0]["messages"][1]["content"]


def test_narrated_format_forbids_speaking_shots(api):
    c, use = api
    bad = _chapters(1, 2, [("speaking", "Ava")])
    fake = use(bad, bad, _chapters(1, 2))
    r = c.post("/frame-slice/ai/script", json={**BRIEF, "scenes": 1, "shots_per_scene": 2})
    assert r.status_code == 200 and "no shot may be speaking" in fake.calls[1]["messages"][-1]["content"]


def test_presenter_format_needs_one_speaker_and_some_non_speaking_shots(api):
    c, use = api
    two = _chapters(2, 2, [("speaking", "Ava"), ("action", ""), ("speaking", "Leo"), ("visual", "")])
    nospeak = _chapters(2, 2)
    good = _chapters(2, 2, [("speaking", "Ava"), ("action", ""), ("speaking", "Ava"), ("visual", "")])
    fake = use(two, nospeak, good)
    body = {**BRIEF, "format": "presenter", "scenes": 2, "shots_per_scene": 2}
    r = c.post("/frame-slice/ai/script", json=body)
    assert r.status_code == 200
    scenes = r.json()["scenes"]
    assert [(s["kind"], s["voice"]) for s in scenes] == [("speaking", "Ava"), ("action", "narrator"),
                                                         ("speaking", "Ava"), ("visual", "narrator")]
    assert "exactly one character speaks" in fake.calls[1]["messages"][-1]["content"]
    assert "some shots must be speaking" in fake.calls[2]["messages"][-1]["content"]


def test_a_presenter_video_cannot_be_all_talking_head(api):
    c, use = api
    allspeak = _chapters(1, 2, [("speaking", "Ava"), ("speaking", "Ava")])
    fake = use(allspeak, _chapters(1, 2, [("speaking", "Ava"), ("action", "")]))
    r = c.post("/frame-slice/ai/script", json={**BRIEF, "format": "presenter", "scenes": 1, "shots_per_scene": 2})
    assert r.status_code == 200
    assert "too many speaking shots (2 of 2)" in fake.calls[1]["messages"][-1]["content"]


def test_dialogue_format_needs_two_different_speakers(api):
    c, use = api
    one = _chapters(2, 2, [("speaking", "Ava"), ("action", ""), ("speaking", "Ava"), ("visual", "")])
    two = _chapters(2, 2, [("speaking", "Ava"), ("action", ""), ("speaking", "Leo"), ("visual", "")])
    fake = use(one, two)
    r = c.post("/frame-slice/ai/script", json={**BRIEF, "format": "dialogue", "scenes": 2, "shots_per_scene": 2})
    assert r.status_code == 200
    assert "at least two different characters" in fake.calls[1]["messages"][-1]["content"]


def test_a_speaker_must_be_in_the_cast_and_only_speaking_shots_have_one(api):
    c, use = api
    ghost = _chapters(1, 2, [("speaking", "Zed"), ("action", "")])
    chatty = _chapters(1, 2, [("speaking", "Ava"), ("action", "Ava")])
    fake = use(ghost, chatty, _chapters(1, 2, [("speaking", "Ava"), ("action", "")]))
    r = c.post("/frame-slice/ai/script", json={**BRIEF, "format": "presenter", "scenes": 1, "shots_per_scene": 2})
    assert r.status_code == 200
    assert "'Zed' is not in the cast" in fake.calls[1]["messages"][-1]["content"]
    assert "speaker must be empty" in fake.calls[2]["messages"][-1]["content"]


def test_style_sheet_must_contain_the_cast_by_name(api):
    c, use = api
    fake = use({"style": "s", "sheet": SHEET}, {"style": "s", "sheet": {**SHEET, "characters": ["Ava, a young woman", "Leo: a man"]}})
    body = {**BRIEF, "cast": CAST, "shots": [{"id": "scene1_shot1", "kind": "speaking", "voice": "Leo", "beat": "x"}]}
    r = c.post("/frame-slice/ai/style", json=body)
    assert r.status_code == 200 and len(r.json()["sheet"]["characters"]) == 2
    assert "no character named 'Leo'" in fake.calls[1]["messages"][-1]["content"]
    assert "- Leo: the late starter" in fake.calls[0]["messages"][1]["content"]


def test_a_speaking_shot_needs_its_speaker_on_the_sheet_and_in_uses(api):
    c, use = api
    speak = {"id": "scene1_shot1", "title": "t", "beat": "Idea.", "kind": "speaking", "voice": "Zed"}
    body = {**BRIEF, "style": "s", "sheet": SHEET, "shots": [speak]}
    r = c.post("/frame-slice/ai/frames", json=body)
    assert r.status_code == 422 and "Zed" in r.json()["detail"]
    speak["voice"] = "Ava"
    only_prop = _frame(1, uses=("a plant pot",), start="Yellow background. A plant pot stands alone.")
    fake = use({"shots": [only_prop]}, {"shots": [_frame(1)]})
    assert c.post("/frame-slice/ai/frames", json=body).status_code == 200
    assert "the speaker 'Ava' must be in `uses`" in fake.calls[1]["messages"][-1]["content"]


def test_lines_show_the_model_who_speaks_each_shot(api):
    c, use = api
    ok = "Early savings have more years to grow on their own."
    fake = use({"shots": [{"id": "scene1_shot1", "first": ok, "second": OTHER},
                          {"id": "scene1_shot2", "first": ok, "second": OTHER}]})
    shots = [_shot(1, motion_a="a", motion_b="b", kind="speaking", voice="Ava"), _shot(2, motion_a="a", motion_b="b")]
    r = c.post("/frame-slice/ai/lines", json={**BRIEF, "format": "dialogue", "shots": shots})
    assert r.status_code == 200
    user = fake.calls[0]["messages"][1]["content"]
    assert '"voice": "Ava"' in user and '"voice": "narrator"' in user and "Daniel" in user   # dialogue example included


def test_realistic_look_and_scene_kinds_are_saved_with_the_project(api, tmp_path, monkeypatch):
    from app import frame_slice
    monkeypatch.setattr(frame_slice, "FS_ROOT", tmp_path)
    c, _ = api
    m = json.loads(frame_slice.EXAMPLE_MANIFEST.read_text(encoding="utf-8"))
    pid = c.post("/frame-slice/projects", json={**m, "look": "realistic"}).json()["project_id"]
    assert c.get(f"/frame-slice/projects/{pid}").json()["manifest"]["look"] == "realistic"
    r = c.post("/frame-slice/projects", json={**m, "look": "cartoonish"})
    assert r.status_code == 422 and "look" in r.json()["detail"]


def test_a_dialogue_speaker_is_not_written_as_talking_to_camera(api):
    c, use = api
    to_camera = {**_frame(1), "motion_a": "Ava raises a hand while speaking to camera."}
    fixed = {**_frame(1), "motion_a": "Ava raises a hand while speaking to Leo."}
    speak = {"id": "scene1_shot1", "title": "t", "beat": "Idea.", "kind": "speaking", "voice": "Ava"}
    body = {**BRIEF, "format": "dialogue", "style": "s", "sheet": SHEET, "shots": [speak]}
    fake = use({"shots": [to_camera]}, {"shots": [fixed]})
    assert c.post("/frame-slice/ai/frames", json=body).status_code == 200
    assert "this is a dialogue" in fake.calls[1]["messages"][-1]["content"]
    # a presenter really does talk to camera
    use({"shots": [to_camera]})
    assert c.post("/frame-slice/ai/frames", json={**body, "format": "presenter"}).status_code == 200


def test_a_narrator_line_is_longer_than_a_line_a_character_speaks(api):
    c, use = api
    nine = "Early savings have more years to grow on."                     # 8 words: right for a character, too short for a narrator
    narrator = "Early savings have more years to grow, so small amounts compound."   # 11 words
    long_one = "Early savings have more years to grow, so small amounts become big."             # 12 words
    fake = use({"shots": [{"id": "scene1_shot1", "first": narrator, "second": narrator},
                          {"id": "scene1_shot2", "first": long_one, "second": long_one}]},
               {"shots": [{"id": "scene1_shot1", "first": narrator, "second": OTHER},
                          {"id": "scene1_shot2", "first": nine, "second": "Patience rewards those who begin early and stay steady."}]})
    shots = [_shot(1, motion_a="a", motion_b="b"), _shot(2, motion_a="a", motion_b="b", kind="speaking", voice="Ava")]
    r = c.post("/frame-slice/ai/lines", json={**BRIEF, "format": "presenter", "shots": shots})
    assert r.status_code == 200 and r.json()["scenes"][1]["line_a"] == nine
    assert "scene1_shot2 first has 12 words, needs 8 to 10" in fake.calls[1]["messages"][-1]["content"]
    assert "NARRATOR line is 9 to 11 words" in fake.calls[0]["messages"][0]["content"]


def test_narrator_only_rewrites_just_the_narrator_and_leaves_character_lines_alone(api):
    c, use = api
    narrator = "Early savings have more years to grow, so small amounts compound."
    fake = use({"shots": [{"id": "scene1_shot1", "first": narrator, "second": OTHER}]})
    shots = [_shot(1, motion_a="a", motion_b="b"),
             _shot(2, motion_a="a", motion_b="b", kind="speaking", voice="Ava", line_a="Hi there friend.", line_b="Let us begin.")]
    r = c.post("/frame-slice/ai/lines", json={**BRIEF, "format": "presenter", "narrator_only": True, "shots": shots})
    assert r.status_code == 200 and [s["id"] for s in r.json()["scenes"]] == ["scene1_shot1"]
    user = fake.calls[0]["messages"][1]["content"]
    assert "Hi there friend." in user and "already_recorded_do_not_write" in user
    bare = [_shot(1, motion_a="a", motion_b="b", kind="speaking", voice="Ava", line_a="x y", line_b="")]
    assert c.post("/frame-slice/ai/lines", json={**BRIEF, "narrator_only": True, "shots": bare + [_shot(2, motion_a="a", motion_b="b")]}).status_code == 422
    allspeak = [_shot(1, motion_a="a", motion_b="b", kind="speaking", voice="Ava", line_a="x y", line_b="z w")]
    assert c.post("/frame-slice/ai/lines", json={**BRIEF, "narrator_only": True, "shots": allspeak}).status_code == 422


def test_thai_line_length_is_counted_in_speech_not_spaces():
    from app import frame_slice_ai as ai
    line = "ยอดขายของเราเติบโตขึ้นเจ็ดสิบสามเปอร์เซ็นต์"          # one token without spaces
    assert len(line.split()) == 1
    assert 6 <= ai._spoken_words(line) <= 12
    assert ai._spoken_words("Our sales grew seventy three percent") == 6      # spaced languages unchanged


def test_length_note_only_for_thai():
    from app import frame_slice_ai as ai
    assert ai._length_note("English") == ""
    assert "Thai letters" in ai._length_note("Thai")


def test_the_lines_prompt_asks_for_one_continuous_speech_and_not_for_first_person_statements():
    for look in ("illustrated", "slides"):
        system = ai._lines_system(look)
        assert "ONE continuous spoken piece" in system and "picks up the thought of the line before it" in system
        assert "line one of the next shot continues line two of the previous shot" in system
        assert "in first person" not in system
    assert 'no "I show"' in ai._lines_system("slides")
    assert "say it aloud in\nwords" in ai._lines_system("slides")


def test_lines_that_open_alike_in_a_row_are_sent_back_to_be_rewritten(api):
    c, use = api
    a, b = "Early savings have more years to grow on their own.", "Early habits matter because time does the heavy lifting."
    fake = use({"shots": [{"id": "scene1_shot1", "first": a, "second": OTHER},
                          {"id": "scene1_shot2", "first": OTHER.replace("Compound", "Compound"), "second": b}]},
               {"shots": [{"id": "scene1_shot1", "first": a, "second": OTHER},
                          {"id": "scene1_shot2", "first": "That patience is why starting early beats saving more later.", "second": b}]})
    shots = [_shot(1, motion_a="a", motion_b="b"), _shot(2, motion_a="a", motion_b="b")]
    r = c.post("/frame-slice/ai/lines", json={**BRIEF, "shots": shots})
    assert r.status_code == 200
    assert r.json()["scenes"][1]["line_a"].startswith("That patience")
    feedback = fake.calls[1]["messages"][-1]["content"]
    assert 'scene1_shot2 first opens with "compound" like the line before it (scene1_shot1 second)' in feedback


def test_recorded_character_lines_are_part_of_the_order_but_are_never_blamed(api):
    c, use = api
    narrator = "Early savings have more years to grow, so small amounts compound."
    # the recorded line opens with "Compound" like OTHER; only the line being written can be asked to change
    shots = [_shot(1, motion_a="a", motion_b="b"),
             _shot(2, motion_a="a", motion_b="b", kind="speaking", voice="Ava",
                   line_a="Compound interest is patient.", line_b="Let us begin the story.")]
    fake = use({"shots": [{"id": "scene1_shot1", "first": narrator, "second": OTHER}]})
    r = c.post("/frame-slice/ai/lines", json={**BRIEF, "format": "presenter", "narrator_only": True, "shots": shots})
    assert r.status_code == 200 and len(fake.calls) == 1


# ------------------------------------------------------------------ the clip length is the user's to set
def test_line_budgets_follow_the_clip_length_and_keep_the_five_second_numbers():
    five = ai._budget(5)
    assert (five.char_min, five.char_max, five.char_ask) == (7, 10, "8 to 10")
    assert (five.narr_min, five.narr_max, five.narr_ask) == (8, 11, "9 to 11")
    four = ai._budget(4)
    assert (four.char_max, four.narr_max) == (8, 8) and four.char_ask == "6 to 8"
    assert ai._budget(8).char_max > ai._budget(6).char_max > five.char_max > four.char_max


def test_every_prompt_states_the_projects_clip_length_not_a_fixed_five():
    for look in ("illustrated", "realistic", "slides"):
        for system in (ai._script_system(look, "narrated", False, 4), ai._frames_system(look, False, 4),
                       ai._lines_system(look, 4)):
            assert "[[" not in system and "10 seconds" not in system
    assert "Every shot is 8 seconds" in ai._script_system("illustrated", "narrated", False, 4)
    assert "one spoken line per 4 seconds" in ai._script_system("illustrated", "narrated", False, 4)
    assert "each 4 seconds" in ai._frames_system("illustrated", False, 4)
    lines = ai._lines_system("illustrated", 4)
    assert "NARRATOR line is 6 to 8 words" in lines and "NEVER more than 8" in lines
    assert "Each shot is 8 seconds" in lines and "over the\nfirst 4 seconds" in lines
    assert "Each shot is 10 seconds" in ai._lines_system("illustrated")        # the default is unchanged


def test_the_script_is_planned_in_shots_of_the_chosen_length(api):
    c, use = api
    fake = use(_chapters(2, 3))
    r = c.post("/frame-slice/ai/script", json={**BRIEF, "scenes": 2, "shots_per_scene": 3, "clip_seconds": 4})
    assert r.status_code == 200, r.text
    assert "6 shots of 8 seconds, 48 seconds in total" in fake.calls[0]["messages"][1]["content"]
    for bad in (3, 11, 4.5):
        assert c.post("/frame-slice/ai/script", json={**BRIEF, "clip_seconds": bad}).status_code == 422


def test_lines_are_held_to_the_shorter_budget_of_a_shorter_clip(api):
    c, use = api
    nine = "Early savings have more years to grow, so wait."                  # 9 words: fine at 5 s, too long at 4 s
    six = "Early savings simply have more time to grow."                       # 8 words
    short = "Starting early gives your money more time."                       # 7 words
    fake = use({"shots": [{"id": "scene1_shot1", "first": nine, "second": short}]},
               {"shots": [{"id": "scene1_shot1", "first": six, "second": short}]})
    body = {**BRIEF, "clip_seconds": 4, "shots": [_shot(1, motion_a="a", motion_b="b")]}
    r = c.post("/frame-slice/ai/lines", json=body)
    assert r.status_code == 200 and r.json()["scenes"][0]["line_a"] == six
    assert "first has 9 words, needs 6 to 8" in fake.calls[1]["messages"][-1]["content"]
    assert "NARRATOR line is 6 to 8 words" in fake.calls[0]["messages"][0]["content"]
    # the same nine words are fine in the default 5 s clip
    use({"shots": [{"id": "scene1_shot1", "first": nine, "second": "Starting early gives your money much more time to grow."}]})
    assert c.post("/frame-slice/ai/lines", json={**body, "clip_seconds": 5}).status_code == 200


# ------------------------------------------------------------------ sound effects
def _sfx_shots(*kinds):
    return [{"id": f"scene1_shot{i}", "title": f"T{i}", "beat": f"Idea {i}", "kind": kind, "voice": "narrator",
             "motion_a": f"A coin drops {i}.", "motion_b": f"The jar fills {i}."} for i, kind in enumerate(kinds, 1)]


def _sfx_answer(*halves):
    """Each shot is (first, second) with no moments (ambience), or (first, first_moment, second, second_moment)."""
    rows = [h if len(h) == 4 else (h[0], "", h[1], "") for h in halves]
    return {"shots": [{"id": f"scene1_shot{i}", "first": a, "first_moment": am, "second": b, "second_moment": bm}
                      for i, (a, am, b, bm) in enumerate(rows, 1)]}


def test_sfx_returns_the_prompts_per_half_ready_to_merge(api):
    c, use = api
    use(_sfx_answer(("a single coin dropping into a glass jar", "the coin lands in the jar", "", ""),
                    ("", "a soft wooden creak slowly opening")))
    r = c.post("/frame-slice/ai/sfx", json={**BRIEF, "look": "realistic", "shots": _sfx_shots("action", "visual")})
    assert r.status_code == 200, r.text
    assert r.json() == {"scenes": [
        {"id": "scene1_shot1", "sfx_a": "a single coin dropping into a glass jar", "sfx_a_moment": "the coin lands in the jar",
         "sfx_b": "", "sfx_b_moment": ""},
        {"id": "scene1_shot2", "sfx_a": "", "sfx_a_moment": "", "sfx_b": "a soft wooden creak slowly opening", "sfx_b_moment": ""}]}


def test_a_moment_needs_a_sound_and_must_be_one_visible_instant(api):
    c, use = api
    good = ("a coin dropping into a jar", "the coin lands in the jar", "", "")
    fake = use(_sfx_answer(("", "the coin lands in the jar", "", "")), _sfx_answer(good))
    r = c.post("/frame-slice/ai/sfx", json={**BRIEF, "look": "realistic", "shots": _sfx_shots("action")})
    assert r.status_code == 200 and r.json()["scenes"][0]["sfx_a_moment"] == "the coin lands in the jar"
    assert "no sound" in fake.calls[1]["messages"][-1]["content"]
    fake = use(_sfx_answer(("a coin dropping into a jar", "something happens", "", "")), _sfx_answer(good))
    assert c.post("/frame-slice/ai/sfx", json={**BRIEF, "look": "realistic", "shots": _sfx_shots("action")}).status_code == 200
    assert "visible instant" in fake.calls[1]["messages"][-1]["content"] or "one visible instant" in fake.calls[1]["messages"][-1]["content"]


def test_each_look_gets_its_own_kind_of_sound_design(api):
    c, use = api
    sent = {}
    for look, effect in [("illustrated", "a bubbly cartoon pop"), ("realistic", "paper sliding on a wooden desk")]:
        fake = use(_sfx_answer((effect, "")))
        assert c.post("/frame-slice/ai/sfx", json={**BRIEF, "look": look, "shots": _sfx_shots("action")}).status_code == 200
        sent[look] = fake.calls[0]["messages"][0]["content"]
    assert "cartoon sound design" in sent["illustrated"] and "Never cartoon sounds" not in sent["illustrated"]
    assert "Never cartoon sounds" in sent["realistic"] and "cartoon sound design" not in sent["realistic"]
    fake = use(_sfx_answer(("a soft click, then a gentle whoosh", "")))
    slides = {"look": "slides", "characters": [{"name": "Priya", "description": "a presenter"}]}
    assert c.post("/frame-slice/ai/sfx", json={**BRIEF, **slides, "shots": _sfx_shots("speaking")}).status_code == 200
    assert "interface sounds" in fake.calls[0]["messages"][0]["content"]


def test_the_prompt_asks_for_the_briefs_tone_and_only_the_kinds_of_shot_the_video_has(api):
    c, use = api
    fake = use(_sfx_answer(("a soft room tone", "")))
    c.post("/frame-slice/ai/sfx", json={**BRIEF, "look": "illustrated", "shots": _sfx_shots("speaking")})
    system, user = fake.calls[0]["messages"][0]["content"], fake.calls[0]["messages"][1]["content"]
    assert "A serious subject" in system and "no comic sounds" in system        # tone beats look
    assert "speaking: a character is talking" in system and "action: something visibly happens" not in system
    assert "compound interest" in user and "A coin drops 1." in user and "The jar fills 1." in user   # brief and motions
    assert "5 seconds" in system


def test_effects_that_name_speech_or_music_are_sent_back_with_the_reason(api):
    c, use = api
    fake = use(_sfx_answer(("soft background music with a coin dropping", "")),
               _sfx_answer(("a single coin dropping into a glass jar", "")))
    r = c.post("/frame-slice/ai/sfx", json={**BRIEF, "look": "realistic", "shots": _sfx_shots("action")})
    assert r.status_code == 200 and r.json()["scenes"][0]["sfx_a"].startswith("a single coin")
    assert "music" in fake.calls[1]["messages"][-1]["content"]


def test_a_cartoon_sound_in_a_photographic_video_is_sent_back(api):
    c, use = api
    fake = use(_sfx_answer(("a springy boing as the jar lands", "")), _sfx_answer(("a heavy glass jar landing on wood", "")))
    r = c.post("/frame-slice/ai/sfx", json={**BRIEF, "look": "realistic", "shots": _sfx_shots("action")})
    assert r.status_code == 200 and "boing" in fake.calls[1]["messages"][-1]["content"]
    use(_sfx_answer(("a springy boing as the jar lands", "")))                        # the same words are fine in a cartoon
    assert c.post("/frame-slice/ai/sfx", json={**BRIEF, "look": "illustrated", "shots": _sfx_shots("action")}).status_code == 200


def test_sfx_length_and_all_silent_answers_are_refused(api):
    c, use = api
    fake = use(_sfx_answer(("pop", ""), ("", "")), _sfx_answer(("", "a pop of a cork"), ("", "")))
    r = c.post("/frame-slice/ai/sfx", json={**BRIEF, "look": "illustrated", "shots": _sfx_shots("action", "action")})
    assert r.status_code == 200
    assert "needs 3 to 18" in fake.calls[1]["messages"][-1]["content"]
    use(_sfx_answer(("", "")), _sfx_answer(("", "")))
    r = c.post("/frame-slice/ai/sfx", json={**BRIEF, "look": "illustrated", "shots": _sfx_shots("action")})
    assert r.status_code == 502 and "every half is empty" in r.text


def test_sfx_needs_every_shot_in_order_and_the_motion_text_first(api):
    c, use = api
    shots = _sfx_shots("action", "action")
    shots[1]["motion_b"] = ""
    assert c.post("/frame-slice/ai/sfx", json={**BRIEF, "shots": shots}).status_code == 422
    fake = use(_sfx_answer(("a soft click", "")), _sfx_answer(("a soft click", "")))
    r = c.post("/frame-slice/ai/sfx", json={**BRIEF, "shots": _sfx_shots("action", "action")})
    assert r.status_code == 502 and "exactly these ids" in fake.calls[1]["messages"][-1]["content"]

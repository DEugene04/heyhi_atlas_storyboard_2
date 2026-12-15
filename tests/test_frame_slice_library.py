"""
Casting real people from the character library: their photograph is attached to every start frame they
appear in, the AI is told the cast is fixed and never describes them, and the project carries its own copies.
No network, key or GPU.
"""
from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import frame_slice
from app import frame_slice_ai as ai
from bench import h3_three_frame_pipeline as h3
from tests.test_frame_slice_ai import BRIEF, FakeOpenAI, _chapters
from tests.test_h3_sheet_pipeline import FakeClient, _args

LIB = {"Maya": "char_maya", "Leo": "char_leo"}


def _scene(sid="scene1_shot1", **kw):
    return {"id": sid, "start": "Maya stands in a bright office.", "middle": "Same office. Maya lifts a hand.",
            "end": "Same office. Maya nods.", "motion_a": "Maya lifts a hand.", "motion_b": "Maya nods.", **kw}


def _data(**kw):
    return {"style": "photoreal", "look": "realistic", "library": dict(LIB), "scenes": [_scene()], **kw}


def _photos(out: Path, names=("Maya", "Leo")):
    for n in names:
        p = h3.character_path(out, n)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"photo")


def _manifest(tmp_path, data):
    path = tmp_path / "m.json"
    path.write_text(json.dumps(data))
    return h3.load_manifest(path)


# ------------------------------------------------------------------ the pipeline
def test_start_frame_gets_the_sheet_then_each_photo_and_is_told_to_keep_them(tmp_path):
    d = _data(scenes=[_scene(characters=["Maya", "Leo"])], sheet={"props": ["a plant pot"]})
    _photos(tmp_path)
    h3.sheet_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    h3.sheet_path(tmp_path).write_bytes(b"sheet")
    client = FakeClient()
    h3.generate_frames(_args(), d, d["scenes"], tmp_path, client)
    (_, start, names), (_, middle, mnames), (_, end, enames) = client.images.calls
    assert names == ["style_sheet.png", "maya.png", "leo.png"]
    assert "Image 2 is a real photograph of Maya" in start and "Image 3 is a real photograph of Leo" in start
    assert "EXACTLY as in that photograph" in start
    assert mnames == ["scene1_shot1_start.png"] and enames == ["scene1_shot1_middle.png"]   # the end continues from the middle only
    assert "keeps exactly the face, skin, hair, build and clothes" in middle and "keeps exactly" in end


def test_without_a_sheet_the_photos_are_images_one_and_two(tmp_path):
    d = _data(scenes=[_scene(characters=["Leo", "Maya"])])
    _photos(tmp_path)
    client = FakeClient()
    h3.generate_frames(_args(), d, d["scenes"], tmp_path, client)
    assert client.images.calls[0][2] == ["leo.png", "maya.png"]
    assert "Image 1 is a real photograph of Leo" in client.images.calls[0][1]
    assert "STYLE ONLY" not in client.images.calls[0][1]


def test_a_speaker_in_the_library_is_in_their_own_frame_and_a_scene_can_have_nobody(tmp_path):
    d = _data(scenes=[_scene(kind="speaking", voice="Leo"), _scene("scene1_shot2", characters=[])])
    assert h3.scene_characters(d, d["scenes"][0]) == ["Leo"] and h3.scene_characters(d, d["scenes"][1]) == []
    assert h3.scene_characters({"scenes": []}, d["scenes"][0]) == []        # no library: unchanged behaviour


def test_a_project_without_a_library_prompts_exactly_as_before():
    plain = {"style": "photoreal", "look": "realistic", "scenes": [_scene(kind="speaking", voice="Leo")]}
    assert "photograph" not in h3.image_prompt(plain, plain["scenes"][0], "start")
    assert "keeps exactly" not in h3.image_prompt(plain, plain["scenes"][0], "middle")


def test_the_sheet_page_and_its_reuse_wording_contain_no_people_in_library_mode():
    d = _data(sheet={"palette": "warm", "props": ["a plant pot"]})
    assert "NO people at all" in h3.sheet_prompt(d)
    start = h3.image_prompt(d, d["scenes"][0], "start")
    assert "(it contains no people)" in start and "faces" not in start and "props and settings" in start
    plain = {k: v for k, v in d.items() if k != "library"}                      # without a library: unchanged wording
    assert "NO people" not in h3.sheet_prompt(plain) and "people's faces and clothing" in h3.image_prompt(plain, plain["scenes"][0], "start")


def test_missing_photos_stop_before_any_paid_call(tmp_path):
    d = _data(scenes=[_scene(characters=["Maya"])])
    client = FakeClient()
    with pytest.raises(FileNotFoundError, match="Character photographs missing"):
        h3.generate_frames(_args(), d, d["scenes"], tmp_path, client)
    assert not client.images.calls


def test_a_style_reference_cannot_be_mixed_with_a_library(tmp_path):
    ref = tmp_path / "s.png"
    ref.write_bytes(b"x")
    with pytest.raises(ValueError, match="library"):
        h3.generate_frames(_args(style_reference=ref), _data(), _data()["scenes"], tmp_path, FakeClient())


def test_manifest_checks_the_library_and_scene_characters(tmp_path):
    assert _manifest(tmp_path, _data(scenes=[_scene(characters=["Maya"])]))["library"] == LIB
    with pytest.raises(ValueError, match="library"):
        _manifest(tmp_path, _data(library={"Maya": ""}))
    with pytest.raises(ValueError, match="differ only"):
        _manifest(tmp_path, _data(library={"Maya": "a", "maya": "b"}))
    with pytest.raises(ValueError, match="characters"):
        _manifest(tmp_path, _data(scenes=[_scene(characters=["Nobody"])]))
    with pytest.raises(ValueError, match="characters"):
        _manifest(tmp_path, _data(scenes=[_scene(characters=["Maya", "Maya"])]))


# ------------------------------------------------------------------ the API
@pytest.fixture
def client(tmp_path, monkeypatch):
    lib = tmp_path / "lib"
    lib.mkdir()
    Image.new("RGB", (40, 30), (200, 100, 50)).save(lib / "maya.jpeg")           # a non-PNG source, as in the real library
    Image.new("RGB", (40, 30), (50, 100, 200)).save(lib / "leo.png")
    (lib / "index.json").write_text(json.dumps([
        {"char_id": "char_maya", "name": "Maya", "description": "orange tee", "tags": ["female", "realism"], "image_path": "maya.jpeg"},
        {"char_id": "char_leo", "name": "Leo", "description": "plaid shirt", "tags": ["male", "realism"], "image_path": "leo.png"}]))
    monkeypatch.setenv("ATLAS_CHAR_LIB", str(lib))
    monkeypatch.setattr(frame_slice, "FS_ROOT", tmp_path / "projects")
    (tmp_path / "projects").mkdir()
    import main
    return TestClient(main.app)


def _project(**kw):
    return {"style": "s", "look": "realistic", "library": dict(LIB), "scenes": [_scene(characters=["Maya"])], **kw}


def test_the_library_is_listed_with_image_urls_and_served(client):
    rows = client.get("/frame-slice/characters").json()
    assert [r["char_id"] for r in rows] == ["char_maya", "char_leo"] and rows[0]["name"] == "Maya"
    assert client.get(rows[0]["image_url"]).status_code == 200
    assert client.get("/frame-slice/characters/nope/image").status_code == 404


def test_saving_copies_each_photo_into_the_project_as_png(client, tmp_path):
    r = client.post("/frame-slice/projects", json=_project())
    assert r.status_code == 200, r.text
    pid = r.json()["project_id"]
    for name in LIB:
        with Image.open(h3.character_path(tmp_path / "projects" / pid, name)) as im:
            assert im.format == "PNG" and im.size == (40, 30)


def test_an_unknown_library_id_is_refused_and_leaves_no_project(client, tmp_path):
    r = client.post("/frame-slice/projects", json=_project(library={"Maya": "char_nope"}))
    assert r.status_code == 422 and "char_nope" in r.json()["detail"]
    assert not list((tmp_path / "projects").iterdir())


def test_no_library_on_this_machine_is_a_clear_error(client, monkeypatch, tmp_path):
    monkeypatch.setenv("ATLAS_CHAR_LIB", str(tmp_path / "empty"))
    assert client.get("/frame-slice/characters").status_code == 503
    assert client.post("/frame-slice/projects", json=_project()).status_code == 503


# ------------------------------------------------------------------ the AI stages
@pytest.fixture
def ai_client(monkeypatch):
    import main
    c = TestClient(main.app)

    def use(*replies):
        fake = FakeOpenAI(*[r if isinstance(r, str) else json.dumps(r) for r in replies])
        monkeypatch.setattr(ai, "_client", lambda: fake)
        return fake
    return c, use


CAST = [{"name": "Maya", "description": "orange tee, wavy brown hair"}, {"name": "Leo", "description": "plaid shirt, beard"}]
REAL = {"look": "realistic", "characters": CAST}


def test_the_script_is_told_the_cast_is_fixed_and_may_not_invent_one(ai_client):
    c, use = ai_client
    fake = use(_chapters(1, 2, cast=[{"name": "Maya", "role": "host"}, {"name": "Leo", "role": "guest"}]))
    r = c.post("/frame-slice/ai/script", json={**BRIEF, **REAL, "scenes": 1, "shots_per_scene": 2})
    assert r.status_code == 200, r.text
    assert [m["name"] for m in r.json()["cast"]] == ["Maya", "Leo"]
    user, system = fake.calls[0]["messages"][1]["content"], fake.calls[0]["messages"][0]["content"]
    assert "Maya: orange tee" in user and "Never describe a cast member's face" in system


def test_an_invented_cast_member_is_sent_back(ai_client):
    c, use = ai_client
    fake = use(_chapters(1, 2, cast=[{"name": "Priya", "role": "x"}]),
               _chapters(1, 2, cast=[{"name": "Maya", "role": "x"}]))
    assert c.post("/frame-slice/ai/script", json={**BRIEF, **REAL, "scenes": 1, "shots_per_scene": 2}).status_code == 200
    assert "'Priya' is not one of the given characters" in fake.calls[1]["messages"][-1]["content"]


def test_a_dialogue_needs_two_library_characters(ai_client):
    c, use = ai_client
    use()
    body = {**BRIEF, "look": "realistic", "format": "dialogue", "characters": CAST[:1], "scenes": 1, "shots_per_scene": 2}
    assert c.post("/frame-slice/ai/script", json=body).status_code == 422


def test_the_style_sheet_has_no_characters_when_the_cast_is_photographs(ai_client):
    c, use = ai_client
    sheet = {"palette": "warm", "characters": [], "props": ["a plant pot"], "backgrounds": ["a bright office"]}
    fake = use({"style": "s", "sheet": {**sheet, "characters": ["Maya: drawn"]}}, {"style": "s", "sheet": sheet})
    r = c.post("/frame-slice/ai/style", json={**BRIEF, **REAL})
    assert r.status_code == 200 and r.json()["sheet"]["characters"] == []
    assert "characters must be an empty list" in fake.calls[1]["messages"][-1]["content"]
    assert "must NOT contain any" in fake.calls[0]["messages"][0]["content"]
    assert "Priya:" not in fake.calls[0]["messages"][1]["content"]            # the worked example has no drawn cast
    example = fake.calls[0]["messages"][1]["content"]
    assert "the same people" not in example and "wardrobe" not in example     # nor any wording that would draw people


def test_frames_list_the_cast_as_assets_and_return_who_is_in_each_shot(ai_client):
    c, use = ai_client
    sheet = {"palette": "warm", "props": ["a plant pot"], "backgrounds": ["a bright office"]}
    frame = {"id": "scene1_shot1", "uses": ["Maya", "Leo", "a plant pot"],
             "start": "A bright office. Maya on the left and Leo on the right, beside a plant pot.",
             "middle": "Same office. Maya lifts a hand.", "end": "Same scene. Leo nods.",
             "motion_a": "Maya lifts a hand while speaking to Leo.", "motion_b": "Leo nods."}
    fake = use({"shots": [frame]})
    body = {**BRIEF, **REAL, "format": "dialogue", "style": "s", "sheet": sheet,
            "shots": [{"id": "scene1_shot1", "title": "t", "beat": "Idea.", "kind": "speaking", "voice": "Maya"}]}
    r = c.post("/frame-slice/ai/frames", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["scenes"][0]["characters"] == ["Maya", "Leo"] and "uses" not in r.json()["scenes"][0]
    enum = fake.calls[0]["response_format"]["json_schema"]["schema"]["properties"]["shots"]["items"]["properties"]["uses"]["items"]["enum"]
    assert enum == ["Maya", "Leo", "a plant pot"]


def test_frames_without_a_library_do_not_add_characters(ai_client):
    c, use = ai_client
    sheet = {"palette": "warm", "characters": ["Ava, a woman"], "props": ["a plant pot"], "backgrounds": ["b"]}
    use({"shots": [{"id": "scene1_shot1", "uses": ["Ava"], "start": "B. Ava stands.", "middle": "Same b. Lift.",
                    "end": "Same b. Nod.", "motion_a": "Ava lifts.", "motion_b": "Ava nods."}]})
    r = c.post("/frame-slice/ai/frames", json={**BRIEF, "style": "s", "sheet": sheet,
               "shots": [{"id": "scene1_shot1", "title": "t", "beat": "Idea."}]})
    assert r.status_code == 200 and "characters" not in r.json()["scenes"][0]


def test_a_dialogue_too_short_to_hold_two_speakers_is_refused_up_front(ai_client):
    c, use = ai_client
    use()
    body = {**BRIEF, "look": "realistic", "format": "dialogue", "scenes": 1, "shots_per_scene": 3}
    r = c.post("/frame-slice/ai/script", json=body)
    assert r.status_code == 422 and "at least 4 shots" in r.json()["detail"]


def test_the_library_folder_is_the_one_the_rest_of_the_app_uses(monkeypatch, tmp_path):
    from app.libraries import character_library_root
    monkeypatch.delenv("ATLAS_CHAR_LIB", raising=False)
    monkeypatch.setenv("ATLAS_STORAGE_ROOT", str(tmp_path / "_storage" / "atlas_storyboard"))
    assert character_library_root() == (tmp_path / "_storage" / "character_library").resolve()
    import main
    monkeypatch.setenv("ATLAS_CHAR_LIB", str(tmp_path / "custom"))
    assert character_library_root() == (tmp_path / "custom").resolve()
    assert main.character_library_root is character_library_root       # the main app resolves it the same way


# ------------------------------------------------------------------ slides: a presenter in a bubble
def _slides(**kw):
    scene = _scene(kind="speaking", voice="Maya", line_a="Look at this number.", line_b="It doubled.",
                   start="Title slide: 'Sales' with a bar chart.", motion_a="A red circle is drawn round 73%.",
                   motion_b="The circle fades.")
    return {**_data(scenes=[scene]), "look": "slides", "library": {"Maya": "char_maya"}, **kw}


def test_a_slides_video_needs_exactly_one_presenter(tmp_path):
    _manifest(tmp_path, _slides())
    with pytest.raises(ValueError, match="exactly one character"):
        _manifest(tmp_path, _slides(library=dict(LIB)))


def test_the_presenter_is_in_every_slide_and_the_bubble_is_asked_for(tmp_path):
    d = _manifest(tmp_path, _slides(sheet={"props": ["bar chart"]}))
    scene = d["scenes"][0]
    assert h3.scene_characters(d, {**scene, "voice": "narrator", "kind": "action"}) == ["Maya"]
    start = h3.image_prompt(d, scene, "start")
    assert "circular bubble" in start and "chest-up" in start and "photograph of Maya" in start
    assert "Title slide: 'Sales'" in start and "spelled exactly" in start
    end = h3.image_prompt(d, scene, "end")
    assert "every piece of text stay exactly as in Image 1" in end


def test_the_presenter_clip_only_animates_the_bubble_and_the_slide_highlight(tmp_path):
    d = _manifest(tmp_path, _slides())
    prompt = h3.video_prompt(d, d["scenes"][0], "a")
    assert "A red circle is drawn round 73%." in prompt and "bubble in the bottom-right corner" in prompt
    assert "<d>[en] Look at this number.</d>" in prompt


# ------------------------------------------------------------------ slides: the AI stages
PRESENTER = {"characters": [{"name": "Maya", "description": "a woman in an orange top"}]}
DECK = {**BRIEF, "look": "slides", **PRESENTER}
DECK_SHEET = {"palette": "navy #1B2A49", "props": ["a flat bar chart with three navy bars"],
              "backgrounds": ["a white slide with a navy title bar across the top"]}
DECK_FRAME = {"id": "scene1_shot1", "uses": [], "start": "A white slide. Title in the bar: 'Sales'. A big '73%'.",
              "middle": "Same slide. A red circle surrounds the '73%'.", "end": "Same slide. A red arrow points at the bar.",
              "motion_a": "A red circle draws around 73%.", "motion_b": "An arrow draws to the bar."}


def test_a_presentation_needs_exactly_one_presenter_and_is_always_the_presenter_format(ai_client):
    c, use = ai_client
    use()
    assert c.post("/frame-slice/ai/script", json={**BRIEF, "look": "slides"}).status_code == 422
    two = {"characters": PRESENTER["characters"] * 2}
    assert c.post("/frame-slice/ai/script", json={**BRIEF, "look": "slides", **two}).status_code == 422


def test_the_deck_script_is_all_slides_spoken_by_the_presenter(ai_client):
    c, use = ai_client
    cast = [{"name": "Maya", "role": "presenter"}]
    fake = use(_chapters(1, 2, kinds=[("action", ""), ("speaking", "Maya")], cast=cast),
               _chapters(1, 2, kinds=[("speaking", "Maya"), ("speaking", "Maya")], cast=cast))
    r = c.post("/frame-slice/ai/script", json={**DECK, "scenes": 1, "shots_per_scene": 2})
    assert r.status_code == 200, r.text
    assert [(s["kind"], s["voice"]) for s in r.json()["scenes"]] == [("speaking", "Maya")] * 2
    assert "every shot is a slide spoken by the presenter" in fake.calls[1]["messages"][-1]["content"]
    assert "ONE slide" in fake.calls[0]["messages"][0]["content"]


def test_the_deck_style_sheet_has_no_people_and_asks_for_slide_elements(ai_client):
    c, use = ai_client
    fake = use({"style": "s", "sheet": {**DECK_SHEET, "characters": []}})
    r = c.post("/frame-slice/ai/style", json=DECK)
    assert r.status_code == 200 and r.json()["sheet"]["characters"] == []
    system = fake.calls[0]["messages"][0]["content"]
    assert "presentation slide" in system and "ALWAYS an empty list" in system and "wardrobe" not in system
    assert "wardrobe" not in fake.calls[0]["messages"][1]["content"]


def test_deck_frames_need_the_exact_slide_text_and_never_list_the_presenter(ai_client):
    c, use = ai_client
    no_text = {**DECK_FRAME, "start": "A white slide with a title and a big number."}
    fake = use({"shots": [no_text]}, {"shots": [DECK_FRAME]})
    body = {**DECK, "style": "s", "sheet": DECK_SHEET,
            "shots": [{"id": "scene1_shot1", "title": "t", "beat": "Idea.", "kind": "speaking", "voice": "Maya"}]}
    r = c.post("/frame-slice/ai/frames", json=body)
    assert r.status_code == 200, r.text
    assert "exact text in single quotes" in fake.calls[1]["messages"][-1]["content"]
    assert "characters" not in r.json()["scenes"][0] and "uses" not in r.json()["scenes"][0]
    system = fake.calls[0]["messages"][0]["content"]
    assert "FADE IN PLACE" in system and "Never slide or sweep" in system


def test_deck_lines_are_the_presenter_explaining_the_highlight(ai_client):
    c, use = ai_client
    ok = "Early savings have more years to grow on their own."
    fake = use({"shots": [{"id": "scene1_shot1", "first": ok,
                           "second": "Compound growth rewards patience, so begin as early as possible."}]})
    shot = {"id": "scene1_shot1", "title": "t", "beat": "b", "kind": "speaking", "voice": "Maya",
            "motion_a": "A circle draws.", "motion_b": "An arrow draws."}
    r = c.post("/frame-slice/ai/lines", json={**DECK, "shots": [shot]})
    assert r.status_code == 200, r.text
    assert "Presentation (look slides)" in fake.calls[0]["messages"][0]["content"]


def _frame_with_bubble(path: Path, box=(1302, 630, 1507, 834), size=(1536, 864), content=True):
    """A white slide with a navy-bordered round 'photo' bubble in the corner (and slide content nearby)."""
    from PIL import ImageDraw
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    if content:
        d.rounded_rectangle((60, 250, 1480, 580), 20, fill=(255, 200, 0))      # a wide card ending just above
    d.ellipse(box, fill=(180, 120, 90), outline=(20, 30, 90), width=4)
    img.save(path)


def test_the_presenter_bubble_is_found_by_its_round_shape_not_the_slide_content(tmp_path):
    f = tmp_path / "a.png"
    _frame_with_bubble(f)
    left, top, right, bottom = h3.find_presenter_bubble(Image.open(f))
    assert abs(left - 1302) <= 2 and abs(top - 630) <= 2 and abs(right - 1507) <= 2 and abs(bottom - 834) <= 2
    with pytest.raises(ValueError, match="no round presenter bubble"):
        _frame_with_bubble(f, box=(1302, 630, 1507, 680))                      # a flat sliver is not a bubble
        h3.find_presenter_bubble(Image.open(f))


def test_pasting_puts_the_first_slides_bubble_at_the_same_place_on_a_slide_without_one(tmp_path):
    anchor, target = tmp_path / "anchor.png", tmp_path / "later.png"
    _frame_with_bubble(anchor)
    Image.new("RGB", (1536, 864), "white").save(target)
    h3.paste_presenter_bubble(anchor, target)
    out = Image.open(target)
    assert out.getpixel((1404, 732)) == (180, 120, 90)                           # the bubble's photo is there
    assert out.getpixel((1304, 632)) == (255, 255, 255)                         # the corner outside the circle is untouched
    assert out.getpixel((300, 300)) == (255, 255, 255)
    Image.new("RGB", (800, 450), "white").save(target)
    with pytest.raises(ValueError, match="is .* but the first slide is"):
        h3.paste_presenter_bubble(anchor, target)


def test_later_slides_are_drawn_without_the_presenter_and_get_no_photo(tmp_path):
    first = _scene("scene1_shot1", kind="speaking", voice="Maya", line_a="Hi there.", line_b="Welcome.",
                   start="Title slide: 'Sales'.")
    second = {**first, "id": "scene2_shot1", "start": "Slide: 'Costs' with a pie chart."}
    d = _manifest(tmp_path, {**_slides(sheet={"props": ["bar chart"]}), "scenes": [first, second]})
    _photos(tmp_path, ("Maya",))
    assert h3.pasted_presenter(d, second) and not h3.pasted_presenter(d, first)
    assert h3.start_references(tmp_path, d, first) == [h3.character_path(tmp_path, "Maya")]
    assert h3.start_references(tmp_path, d, second) == []
    assert "photograph of Maya" in h3.image_prompt(d, first, "start")
    later = h3.image_prompt(d, second, "start")
    assert "photograph" not in later and "NO person" in later and "bottom-right corner" in later
    assert "Slide: 'Costs'" in later
    assert "circular bubble" not in later
    assert not h3.pasted_presenter(_data(scenes=[first, second]), second)        # only a presentation does this


def test_the_first_slide_is_made_first_and_its_bubble_is_pasted_on_the_others(tmp_path):
    first = _scene("scene1_shot1", kind="speaking", voice="Maya", line_a="Hi there.", line_b="Welcome.",
                   start="Title slide: 'Sales'.")
    others = [{**first, "id": f"scene{i}_shot1", "start": f"Slide {i}."} for i in (2, 3)]
    d = _manifest(tmp_path, {**_slides(sheet={"props": ["bar chart"]}), "scenes": [first, *others]})
    _photos(tmp_path, ("Maya",))
    h3.sheet_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    h3.sheet_path(tmp_path).write_bytes(b"sheet")
    for sc in (first, *others):                       # only the start frames are missing work: keep the rest
        for ph in ("middle", "end"):
            h3.frame_path(tmp_path, sc["id"], ph).write_bytes(b"x")
    pasted = []
    client = FakeClient()
    real = h3.paste_presenter_bubble
    h3.paste_presenter_bubble = lambda a, t: pasted.append((a.name, t.name))
    # the fake image API returns a stub, so the first slide gets a real bubble for the paste to find
    orig_call = h3.call_image_api

    def call(client_, args, prompt, refs, target, out):
        orig_call(client_, args, prompt, refs, target, out)
        if target.name == "scene1_shot1_start.png":
            _frame_with_bubble(target)
    h3.call_image_api = call
    try:
        h3.generate_frames(_args(workers=3), d, d["scenes"], tmp_path, client)
    finally:
        h3.paste_presenter_bubble, h3.call_image_api = real, orig_call
    opening = [c for c in client.images.calls if "opening frame" in c[1]]
    assert len(opening) == 3 and "Title slide" in opening[0][1]
    assert not any("photograph" in c[1] for c in opening[1:])
    assert sorted(pasted) == [("scene1_shot1_start.png", "scene2_shot1_start.png"),
                              ("scene1_shot1_start.png", "scene3_shot1_start.png")]


# ------------------------------------------------------------------ one clip length for the whole project
def test_the_manifest_carries_the_clip_length_and_rejects_nonsense(tmp_path):
    assert h3.clip_seconds(_manifest(tmp_path, _data())) == 5               # no value: the default
    assert h3.clip_seconds(_manifest(tmp_path, _data(clip_seconds=4))) == 4
    for bad in (3, 11, 4.5, "5", True):
        with pytest.raises(ValueError, match="clip_seconds"):
            _manifest(tmp_path, _data(clip_seconds=bad))


def test_the_stages_take_their_clip_length_from_the_project_not_from_the_request(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(h3, "render_video", lambda args, data, scenes, out: seen.update(render=(args.seconds, args.clip_seconds)))
    monkeypatch.setattr(h3, "narrate_clips", lambda args, data, scenes, out: seen.update(narrate=(args.seconds, args.clip_seconds)))
    for length in (4, 7):
        manifest = tmp_path / "m.json"
        manifest.write_text(json.dumps(_data(clip_seconds=length)))
        for stage in ("render", "narrate"):
            assert h3.main([stage, "--manifest", str(manifest), "--output-dir", str(tmp_path)]) == 0
            assert seen[stage] == (length, length)
    manifest.write_text(json.dumps(_data()))
    h3.main(["render", "--manifest", str(manifest), "--output-dir", str(tmp_path)])
    assert seen["render"] == (5, 5)
    h3.main(["render", "--manifest", str(manifest), "--output-dir", str(tmp_path), "--seconds", "6", "--clip-seconds", "4"])
    assert seen["render"] == (6, 4)                                          # an explicit command-line value still wins


def test_the_clip_length_is_saved_with_the_project_and_defaults_to_five(client):
    pid = client.post("/frame-slice/projects", json=_project(clip_seconds=4)).json()["project_id"]
    assert client.get(f"/frame-slice/projects/{pid}").json()["manifest"]["clip_seconds"] == 4
    other = client.post("/frame-slice/projects", json=_project()).json()["project_id"]
    assert client.get(f"/frame-slice/projects/{other}").json()["manifest"]["clip_seconds"] == 5
    assert client.post("/frame-slice/projects", json=_project(clip_seconds=3)).status_code == 422
    assert client.put(f"/frame-slice/projects/{pid}", json=_project(clip_seconds=6)).json()["manifest"]["clip_seconds"] == 6
    assert client.get("/frame-slice/defaults").json()["script_defaults"]["clip_seconds"] == 5

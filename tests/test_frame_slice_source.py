"""
Frame slice source-document planning: the outline stage and the script stage that follows it.
Same scripted fake OpenAI client as test_frame_slice_ai: no network, no key.
"""
from __future__ import annotations

import pymupdf
import pytest

from app import frame_slice_source as src
from test_frame_slice_ai import BRIEF, CAST, _chapters, api  # noqa: F401  (api is a fixture)

URL = "/frame-slice/ai/outline"
DOC = ("Compound interest pays interest on interest. A saver who puts away 200 a month at 7 percent for 40 years "
       "ends with about 525000, while starting 10 years later gives about 244000. " * 3).encode()


def outline(n=2, points=2, **over):
    base = {"brief": "A short video about how early saving compounds, for new graduates.",
            "chapters": [{"title": f"Chapter {i}", "covers": "what it teaches",
                          "points": [f"Fact {i}-{j}" for j in range(1, points + 1)], "source": "page 1"}
                         for i in range(1, n + 1)],
            "left_out": ["Tax rules"]}
    return {**base, **over}


def post(c, text=DOC, name="a.txt", **form):
    data = {"scenes": "2", "shots_per_scene": "2", **form}
    return c.post(URL, data=data, files={"file": (name, text, "text/plain")})


def test_a_text_file_gives_exactly_the_asked_chapters(api):
    c, use = api
    fake = use(outline())
    r = post(c, focus="the cost of waiting", audience="new graduates", clip_seconds="6")
    assert r.status_code == 200, r.text
    out = r.json()
    assert [ch["title"] for ch in out["chapters"]] == ["Chapter 1", "Chapter 2"] and out["left_out"] == ["Tax rules"]
    assert out["info"]["condensed"] is False and out["info"]["scenes"] == 2
    user = fake.calls[0]["messages"][1]["content"]
    assert "Plan 2 chapters of 2 shots each: every chapter is 24 seconds (2 shots of 12 s), the whole video 48 seconds" in user
    assert "Focus requested by the user: the cost of waiting" in user and "Compound interest pays" in user
    assert fake.calls[0]["response_format"]["json_schema"]["strict"] is True


def test_pasted_text_works_without_a_file(api):
    c, use = api
    use(outline())
    r = c.post(URL, data={"text": DOC.decode(), "scenes": "2", "shots_per_scene": "2"})
    assert r.status_code == 200, r.text


def test_no_focus_tells_the_model_to_choose(api):
    c, use = api
    fake = use(outline())
    post(c)
    assert "No focus given" in fake.calls[0]["messages"][1]["content"]


def test_wrong_chapter_count_is_sent_back_once(api):
    c, use = api
    fake = use(outline(n=3), outline(n=2))
    r = post(c)
    assert r.status_code == 200 and len(fake.calls) == 2
    assert "need exactly 2 chapters, got 3" in fake.calls[1]["messages"][-1]["content"]


def test_too_many_points_for_the_shots_are_sent_back(api):
    c, use = api
    fake = use(outline(points=5), outline(points=4))
    r = post(c)
    assert r.status_code == 200
    assert "at most 4" in fake.calls[1]["messages"][-1]["content"]


def test_a_number_that_is_not_in_the_document_is_sent_back(api):
    c, use = api
    bad = outline()
    bad["chapters"][0]["points"] = ["Saving 200 a month for 40 years at 7 percent gives 525000", "It grows to 999000"]
    fake = use(bad, outline())
    r = post(c)
    assert r.status_code == 200
    problem = fake.calls[1]["messages"][-1]["content"]
    assert "'999000'" in problem and "'525000'" not in problem


def test_numbers_written_with_separators_still_match_the_document(api):
    c, use = api
    doc = ("The programme refunded 1 200 customers in 2024, and 525000 went back to savers. " * 4).encode()   # a PDF lays 1,200 out as '1 200'
    ok = outline()
    ok["chapters"][0]["points"] = ["It refunded 1,200 customers in 2024", "About 525,000 went back to savers"]
    fake = use(ok)
    assert post(c, doc).status_code == 200 and len(fake.calls) == 1


def test_two_bad_answers_in_a_row_stay_a_502(api):
    c, use = api
    use(outline(n=1), outline(n=1), outline(n=1))
    r = post(c)
    assert r.status_code == 502 and "need exactly 2 chapters" in r.json()["detail"]


def test_a_pdf_is_read_page_by_page(api):
    c, use = api
    doc = pymupdf.open()
    for i in range(1, 3):
        doc.new_page().insert_text((72, 72), f"Page {i}: " + "The refund window is 30 days. " * 12)
    fake = use(outline())
    r = post(c, doc.tobytes(), "policy.pdf")
    assert r.status_code == 200, r.text
    user = fake.calls[0]["messages"][1]["content"]
    assert "[page 1]" in user and "[page 2]" in user and "refund window" in user


def test_a_long_document_is_condensed_in_sections_first(api, monkeypatch):
    c, use = api
    monkeypatch.setattr(src, "DIRECT_CHARS", 3000)
    monkeypatch.setattr(src, "SECTION_CHARS", 3500)
    text = "\n\n".join(f"Paragraph {i}. " + "Refunds take 30 days. " * 40 for i in range(20)).encode()
    sections = src._sections(src.split_text(text.decode()))
    assert len(sections) > 1
    fake = use(*[{"digest": f"Digest {i}: refunds take 30 days."} for i in range(len(sections))], outline())
    r = post(c, text, focus="refunds")
    assert r.status_code == 200, r.text
    assert len(fake.calls) == len(sections) + 1 and r.json()["info"]["condensed"] is True
    plan_call = next(call for call in fake.calls if "chapter_plan" == call["response_format"]["json_schema"]["name"])
    assert "digests of its sections" in plan_call["messages"][1]["content"] and "Digest 0" in plan_call["messages"][1]["content"]
    digest_calls = [call for call in fake.calls if call["response_format"]["json_schema"]["name"] == "digest"]
    assert all("Focus: refunds" in call["messages"][1]["content"] for call in digest_calls)


@pytest.mark.parametrize("name,body,status", [
    ("a.docx", b"x" * 500, 415),
    ("a.txt", b"too short", 422),
    ("a.txt", b"\xff\xfe\x00bad" * 100, 422),
])
def test_unusable_uploads_are_refused_before_any_model_call(api, name, body, status):
    c, use = api
    fake = use()
    assert post(c, body, name).status_code == status and fake.calls == []


def test_a_scanned_pdf_with_no_text_is_refused(api):
    c, use = api
    doc = pymupdf.open()
    doc.new_page()
    use()
    r = post(c, doc.tobytes(), "scan.pdf")
    assert r.status_code == 422 and "almost no text" in r.json()["detail"]


def test_nothing_given_is_422(api):
    c, use = api
    use()
    assert c.post(URL, data={"scenes": "2"}).status_code == 422


def test_chapter_and_length_limits(api):
    c, use = api
    use()
    assert post(c, scenes="9").status_code == 422
    assert post(c, shots_per_scene="6").status_code == 422
    assert post(c, clip_seconds="3").status_code == 422


# ------------------------------------------------------------------ the script follows the outline
def planned(n):
    return outline(n=n)["chapters"]


def test_the_script_is_written_around_the_outline(api):
    c, use = api
    fake = use(_chapters(2, 2))
    r = c.post("/frame-slice/ai/script", json={**BRIEF, "scenes": 2, "shots_per_scene": 2, "outline": planned(2)})
    assert r.status_code == 200, r.text
    user = fake.calls[0]["messages"][1]["content"]
    assert "FIXED" in user and "Chapter 1: Chapter 1" in user and "- Fact 2-2" in user
    assert "Use no fact, number or claim beyond" in user


def test_an_outline_with_the_wrong_number_of_chapters_is_refused(api):
    c, use = api
    fake = use()
    r = c.post("/frame-slice/ai/script", json={**BRIEF, "scenes": 3, "shots_per_scene": 2, "outline": planned(2)})
    assert r.status_code == 422 and "plan it again" in r.json()["detail"] and fake.calls == []


def test_without_an_outline_the_script_is_unchanged(api):
    c, use = api
    fake = use(_chapters(2, 2))
    c.post("/frame-slice/ai/script", json={**BRIEF, "scenes": 2, "shots_per_scene": 2})
    assert "FIXED" not in fake.calls[0]["messages"][1]["content"]

import json

from h3_image_studio import enhancer as e


def test_each_mode_reads_its_own_template_and_system_prompt():
    assert "CHARACTER SWAP" in e.task_template(e.SWAP, e.OFFICIAL)
    assert e.task_template(e.EDIT, e.OFFICIAL) != e.task_template(e.TEXT_TO_IMAGE, e.OFFICIAL)
    assert e.task_template(e.TEXT_TO_IMAGE, e.DETAILED) != e.task_template(e.TEXT_TO_IMAGE, e.OFFICIAL)
    # the detailed writer is text to image only: an edit keeps the official edit template whatever the style
    assert e.task_template(e.EDIT, e.DETAILED) == e.task_template(e.EDIT, e.OFFICIAL)
    assert "character-swap" in e.system_prompt(e.SWAP, e.OFFICIAL)
    assert "ASPECT_RATIO" in e.system_prompt(e.TEXT_TO_IMAGE, e.DETAILED)
    assert "JSON" in e.system_prompt(e.TEXT_TO_IMAGE, e.OFFICIAL)


def test_fill_template():
    assert e.fill_template("A {input text} B", "cat") == "A cat B"
    assert e.fill_template("no marker", "cat").endswith("User input: cat\noutput_text:")
    assert "{input text}" in e.task_template(e.SWAP, e.OFFICIAL)


def test_pictures_to_use():
    assert e.pictures_to_use(e.TEXT_TO_IMAGE, "a cat", 3) == 0
    assert e.pictures_to_use(e.EDIT, "make it red", 3) == 1
    assert e.pictures_to_use(e.EDIT, "use the style of <Picture 3>", 5) == 3
    assert e.pictures_to_use(e.SWAP, "swap", 4) == 2
    assert e.pictures_to_use(e.EDIT, "<Picture 9>", 2) == 2          # never more than uploaded


def test_json_answer_with_fence_and_thinking():
    raw = '<think>hmm {not json}</think>\n```json\n' + json.dumps(
        {"expanded_caption": "A red fox in snow.", "aspect_ratio": "3:2"}) + "\n```"
    assert e.read_answer(raw, e.TEXT_TO_IMAGE, e.OFFICIAL) == ("A red fox in snow.", "3:2")


def test_edit_answer_uses_target_aspect_ratio_key():
    raw = json.dumps({"expanded_caption": "Same photo, red jacket.", "target_aspect_ratio": "4:3"})
    assert e.read_answer(raw, e.EDIT, e.OFFICIAL) == ("Same photo, red jacket.", "4:3")


def test_detailed_answer_is_plain_text_with_a_ratio_line():
    raw = ("A quiet harbour at dawn with fishing boats moored along a stone quay.\n[Lighting]\nSoft pink light.\n"
           "ASPECT_RATIO: 16:9")
    caption, ratio = e.read_answer(raw, e.TEXT_TO_IMAGE, e.DETAILED)
    assert ratio == "16:9" and caption.startswith("A quiet harbour") and "ASPECT_RATIO" not in caption


def test_swap_answer_is_one_flattened_paragraph():
    raw = ('Replace the man in <Picture 1> with the character from <Picture 2>. Keep his pose.\n'
           'Preserve the background and everyone else in the scene.')
    caption, ratio = e.read_answer(raw, e.SWAP, e.OFFICIAL)
    assert "\n" not in caption and ratio == "" and caption.startswith("Replace the man")


def test_unusable_answer_is_empty():
    assert e.read_answer("sorry, I can't", e.TEXT_TO_IMAGE, e.OFFICIAL) == ("", "")
    assert e.read_answer("<think>never finished", e.EDIT, e.OFFICIAL) == ("", "")


def test_text_to_image_templates_carry_the_tag_rules():
    for style in e.STYLES:
        template = e.task_template(e.TEXT_TO_IMAGE, style)
        assert "Tags (mandatory" in template and "{tag_rules}" not in template and "{input text}" in template
        for tag in ("<Subject N>", "<Object N>", "<Background N>"):
            assert tag in template
        assert "never name an entity again" in template
    assert "[Tags]" in e.task_template(e.TEXT_TO_IMAGE, e.DETAILED)


def test_edit_template_gets_the_three_tag_kinds_and_swap_stays_as_trained():
    template = e.task_template(e.EDIT, e.OFFICIAL)
    assert "Tag kinds (mandatory" in template and "{tag_rules}" not in template and "{input text}" in template
    for tag in ("<Subject N>", "<Object N>", "<Background N>"):
        assert tag in template
    assert template.index("## Output contract") < template.index("Tag kinds (mandatory") < template.index("User input:")
    assert "Tag" not in e.task_template(e.SWAP, e.OFFICIAL)


def test_every_template_marker_is_filled():
    for mode in e.MODES:
        for style in e.STYLES:
            assert "{tag_rules}" not in e.task_template(mode, style)


def test_detailed_answer_with_subject_tags_is_kept_whole():
    raw = ("A bright office photograph in landscape format.\n[Tags]\nThe man at the desk is <Subject 1>. "
           "The closed laptop in front of him is <Object 1>.\n[Action]\n<Subject 1> opens <Object 1>.\n"
           "ASPECT_RATIO: 3:2")
    caption, ratio = e.read_answer(raw, e.TEXT_TO_IMAGE, e.DETAILED)
    assert ratio == "3:2" and "<Subject 1> opens <Object 1>." in caption

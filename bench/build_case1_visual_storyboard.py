"""Build a review sheet and HTML gallery from case 1 concept frames."""

from __future__ import annotations

from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "_storage/three_use_case_demos/case1_substyles/minimal"
IMAGES = BASE / "preview_images"
ENDS = BASE / "preview_end_images"
SOURCE = BASE / "storyboard_v2.md"


def rows():
    for line in SOURCE.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        columns = [column.strip() for column in line.strip("|").split("|")]
        if len(columns) != 6 or not columns[0][:2].isdigit():
            continue
        number = int(columns[0][:2])
        yield number, *columns


def font(size):
    for path in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def make_sheet():
    width, height = 1536, 1710
    sheet = Image.new("RGB", (width, height), "#F1F2F4")
    draw = ImageDraw.Draw(sheet)
    for number, timing, *_ in rows():
        path = IMAGES / f"shot{number:02d}.png"
        if not path.is_file():
            raise FileNotFoundError(path)
        thumb = Image.open(path).convert("RGB").resize((496, 279), Image.Resampling.LANCZOS)
        col = (number - 1) % 3
        row = (number - 1) // 3
        x, y = 12 + col * 512, 12 + row * 342
        sheet.paste(thumb, (x, y))
        draw.text((x + 4, y + 291), timing.replace(" / ", "  |  "),
                  font=font(20), fill="#202020")
    output = BASE / "storyboard_preview_contact.jpg"
    sheet.save(output, quality=93)
    return output


def make_gallery():
    cards = []
    for number, timing, narration, first, action, last, text in rows():
        cards.append(f"""
          <article class="card">
            <div class="pair">
              <a href="preview_images/shot{number:02d}.png" target="_blank"><span>Opening frame</span>
                <img src="preview_images/shot{number:02d}.png" alt="Shot {number:02d} opening frame"></a>
              <a href="preview_end_images/shot{number:02d}_end.png" target="_blank"><span>Closing frame</span>
                <img src="preview_end_images/shot{number:02d}_end.png" alt="Shot {number:02d} closing frame"></a>
            </div>
            <div class="body">
              <h2>{escape(timing)}</h2>
              <p><strong>What moves:</strong> {escape(action)}</p>
              <p><strong>End of shot:</strong> {escape(last)}</p>
            </div>
          </article>""")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Use case 1 visual storyboard</title><style>
body{{font:16px/1.45 Arial,sans-serif;margin:0;background:#f1f2f4;color:#232323}}
header{{background:#fff;padding:28px 4vw;border-bottom:1px solid #ddd}}
h1{{font-size:30px;margin:0 0 8px}}header p{{max-width:850px;margin:0}}
main{{display:grid;grid-template-columns:1fr;gap:18px;padding:24px 4vw;max-width:1550px;margin:auto}}
.card{{background:#fff;border:1px solid #ddd;border-radius:10px;overflow:hidden}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:8px;padding:8px;background:#e6e8ea}}
.pair a{{color:#222;text-decoration:none;font-weight:bold}}.pair span{{display:block;padding:4px 6px}}
.card img{{display:block;width:100%;aspect-ratio:16/9;object-fit:cover}}
.body{{padding:14px 18px}}h2{{font-size:20px;margin:0 0 8px}}p{{margin:6px 0}}
</style></head><body><header><h1>Use case 1: animated explainer storyboard</h1>
<p>Fifteen proposed start/end image pairs for review before MiniMax rendering. Click an image to inspect it at full size. The written motion target appears below each pair. These are generated visual targets; no MiniMax video has been rendered from them.</p>
</header><main>{''.join(cards)}</main></body></html>"""
    output = BASE / "storyboard_preview.html"
    output.write_text(html, encoding="utf-8")
    return output


def make_pair_sheets():
    outputs = []
    for first in (1, 6, 11):
        sheet = Image.new("RGB", (1500, 2280), "#F1F2F4")
        draw = ImageDraw.Draw(sheet)
        for row, number in enumerate(range(first, first + 5)):
            opening = IMAGES / f"shot{number:02d}.png"
            closing = ENDS / f"shot{number:02d}_end.png"
            for col, path in enumerate((opening, closing)):
                if not path.is_file():
                    raise FileNotFoundError(path)
                image = Image.open(path).convert("RGB").resize((720, 405), Image.Resampling.LANCZOS)
                x, y = 10 + col * 750, 10 + row * 455
                sheet.paste(image, (x, y))
                label = f"Shot {number:02d} - {'opening' if col == 0 else 'closing'}"
                draw.text((x + 4, y + 412), label, font=font(22), fill="#202020")
        output = BASE / f"storyboard_pairs_{first:02d}_{first+4:02d}.jpg"
        sheet.save(output, quality=93)
        outputs.append(output)
    return outputs


if __name__ == "__main__":
    print(make_sheet())
    print(make_gallery())
    for output in make_pair_sheets():
        print(output)

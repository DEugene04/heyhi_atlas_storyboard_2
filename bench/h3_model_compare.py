"""
bench/h3_model_compare.py

Compare MiniMax H3 models (or settings) on the SAME hard scenes. Standalone: it does
not touch the Studio or PDF-review pipelines, so nothing is simplified for the model.

Every case runs on every variant with the identical prompt, images, duration and seed,
so the only thing that differs between two clips is the variant. A variant is one
sd-server (a model) plus optional resolution / steps / turbo settings, so the same
script also runs the "free" tests (more steps, 768P) against a single server.

Run from the repo root, ideally on the GPU box (the clip download then skips the slow
Tailscale link):

  python bench/h3_model_compare.py bench/h3_compare.example.json
  python bench/h3_model_compare.py my_config.json --dry-run          # validate only
  python bench/h3_model_compare.py my_config.json --case hard_1 --variant q6_full
  python bench/h3_model_compare.py my_config.json --force            # redo finished clips

Output (default _storage/h3/model_compare/):
  <case>/<variant>.mp4     one clip per case x variant (finished clips are skipped on rerun)
  manifest.json            seed, task, generation seconds and the request for every clip
  index.html               one row per case, one column per variant, videos side by side

Config (JSON):
  {
    "compression": 90,        # WebM quality 1-100; the client default of 50 is lossy
                              # enough to blur mouths, which would hide model differences
    "variants": [
      {"name": "q4_pruned", "url": "http://127.0.0.1:8002",
       "resolution": "480P", "steps": 8, "turbo": false,
       "ref2va_url": "http://127.0.0.1:8001"}        # optional: only for cases with "images"
    ],
    "cases": [
      {"name": "hard_1", "prompt": "...", "duration": 8, "aspect_ratio": "16:9", "seed": 1234,
       "first_frame": "start.png",                   # start frame (FL2VA server)
       "end_frame": "end.png",                       # optional end frame (sd-server `end_image`)
       "images": ["a.png", "b.png"],                 # reference images (Ref2VA); not with frames
       "extra_images": {"<request field>": "path.png"}}   # any other image field, by name
    ]
  }

Use a start frame, or a start frame plus an end frame; FL2VA has no mid frame. Reference images
cannot be combined with start/end frames (the sd-server fails the job). The research notes
record an open sd.cpp issue (#2413) where an end frame next to a start frame makes the
model ignore the start frame, so check that the clip really begins on the start frame.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import requests

from app.clients.video_minimax_h3_client import (
    MinimaxH3Client, MinimaxH3Error, _encode_image, frame_size,
)

DEFAULT_OUT = Path("_storage/h3/model_compare")
DEFAULT_COMPRESSION = 90
DEFAULT_SEED = 1234


class CompareClient(MinimaxH3Client):
    """The production client plus extra named images in the request body."""

    extra_images: dict[str, Path] = {}

    def _submit(self, base: str, body: dict) -> dict:
        side = max(body["width"], body["height"])
        for field, path in self.extra_images.items():
            body[field] = _encode_image(path, side)
        return super()._submit(base, body)


def _fail(msg: str) -> None:
    sys.exit(f"config error: {msg}")


def _load_config(path: Path) -> dict:
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        _fail(f"cannot read {path}: {e}")
    for key in ("variants", "cases"):
        if not cfg.get(key):
            _fail(f"'{key}' must be a non-empty list")
    for kind in ("variants", "cases"):
        names = [x.get("name") for x in cfg[kind]]
        if not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names):
            _fail(f"every entry in '{kind}' needs a unique non-empty 'name'")
    for v in cfg["variants"]:
        if not v.get("url"):
            _fail(f"variant '{v['name']}' needs a 'url'")
    for c in cfg["cases"]:
        if not isinstance(c.get("prompt"), str) or not c["prompt"]:
            _fail(f"case '{c['name']}' needs a 'prompt'")
        if (c.get("first_frame") or c.get("end_frame")) and c.get("images"):
            _fail(f"case '{c['name']}': 'images' cannot be combined with 'first_frame'/'end_frame'")
        if c.get("end_frame") and not c.get("first_frame"):
            _fail(f"case '{c['name']}': 'end_frame' needs a 'first_frame' (the client routes "
                  "to the FL2VA server by the start frame)")
        paths = [c[k] for k in ("first_frame", "end_frame") if c.get(k)]
        paths += list(c.get("images", [])) + list((c.get("extra_images") or {}).values())
        for p in paths:
            if not Path(p).is_file():
                _fail(f"case '{c['name']}': image not found: {p}")
        if c.get("images") and not any(v.get("ref2va_url") for v in cfg["variants"]):
            _fail(f"case '{c['name']}' uses 'images' but no variant has a 'ref2va_url'")
    return cfg


def _select(items: list[dict], wanted: list[str] | None, kind: str) -> list[dict]:
    if not wanted:
        return items
    known = {x["name"] for x in items}
    missing = [w for w in wanted if w not in known]
    if missing:
        _fail(f"unknown {kind}: {', '.join(missing)} (have: {', '.join(sorted(known))})")
    return [x for x in items if x["name"] in wanted]


def _run_one(case: dict, variant: dict, compression: int) -> tuple[bytes, dict]:
    """Generate one clip; returns (mp4 bytes, manifest entry)."""
    client = CompareClient(
        base_url=variant.get("ref2va_url") or variant["url"],
        fl2va_url=variant["url"],
        resolution=variant.get("resolution"),
        steps=variant.get("steps"),
        timeout_s=variant.get("timeout_s"),
        compression=compression,
        turbo=bool(variant.get("turbo", False)),   # explicit: never inherit ATLAS_H3_TURBO
    )
    extra = {f: Path(p) for f, p in (case.get("extra_images") or {}).items()}
    if case.get("end_frame"):
        extra["end_image"] = Path(case["end_frame"])
    client.extra_images = extra
    out = client.generate(
        case["prompt"],
        [Path(p) for p in case.get("images", [])],
        first_frame=case.get("first_frame"),
        duration=int(case.get("duration", 8)),
        aspect_ratio=case.get("aspect_ratio", "16:9"),
        seed=int(case.get("seed", DEFAULT_SEED)),
        turbo=bool(variant.get("turbo", False)),
    )
    request = {k: v for k, v in out["request"].items() if k not in extra}
    entry = {
        "status": "ok",
        "task": out["task"],
        "seed": out["seed"],
        "generation_seconds": out["generation_seconds"],
        "extra_image_fields": sorted(extra),
        "request": request,
    }
    return out["video_bytes"], entry


def _write_index(out_dir: Path, cfg: dict, manifest: dict) -> None:
    variants = [v["name"] for v in cfg["variants"]]
    head = "".join(f"<th>{html.escape(v)}</th>" for v in variants)
    rows = []
    for c in cfg["cases"]:
        cells = []
        for v in variants:
            clip = f"{c['name']}/{v}.mp4"
            entry = manifest.get(clip.removesuffix(".mp4"), {})
            if (out_dir / clip).is_file():
                note = f"{entry.get('generation_seconds', '?')} s, seed {entry.get('seed', '?')}"
                cells.append(f'<td><video src="{html.escape(clip)}" controls loop muted '
                             f'preload="metadata"></video><div class="n">{html.escape(note)}</div></td>')
            else:
                err = entry.get("error", "not generated")
                cells.append(f'<td class="bad">{html.escape(str(err))[:300]}</td>')
        rows.append(f'<tr><td class="c"><b>{html.escape(c["name"])}</b>'
                    f'<pre>{html.escape(c["prompt"])}</pre></td>{"".join(cells)}</tr>')
    page = (
        "<!doctype html><meta charset=utf-8><title>H3 model comparison</title>"
        "<style>body{font:14px system-ui;margin:16px}table{border-collapse:collapse}"
        "td,th{border:1px solid #8884;padding:8px;vertical-align:top}"
        "video{width:360px;display:block}.n{font-size:12px;opacity:.7}"
        ".c{max-width:320px}pre{white-space:pre-wrap;font-size:12px}"
        ".bad{color:#b00;max-width:360px}</style>"
        f"<h2>H3 model comparison</h2><table><tr><th>case</th>{head}</tr>{''.join(rows)}</table>"
        "<p>Unmute one video at a time. Compare lips, speech, hands and identity drift.</p>"
    )
    (out_dir / "index.html").write_text(page, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--case", action="append", help="run only this case (repeatable)")
    ap.add_argument("--variant", action="append", help="run only this variant (repeatable)")
    ap.add_argument("--force", action="store_true", help="regenerate clips that already exist")
    ap.add_argument("--dry-run", action="store_true", help="validate the config and print the plan")
    args = ap.parse_args()

    cfg = _load_config(args.config)
    compression = int(cfg.get("compression", DEFAULT_COMPRESSION))
    cases = _select(cfg["cases"], args.case, "case")
    variants = _select(cfg["variants"], args.variant, "variant")

    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}

    print(f"{len(cases)} case(s) x {len(variants)} variant(s), WebM quality {compression}")
    for c in cases:
        w, h = frame_size(c.get("aspect_ratio", "16:9"), variants[0].get("resolution") or "480P")
        print(f"  case {c['name']}: {c.get('duration', 8)} s, seed {c.get('seed', DEFAULT_SEED)}, "
              f"{'start' if c.get('first_frame') else ''}{'+end' if c.get('end_frame') else ''}"
              f"{'images' if c.get('images') else ''}"
              f"{'text-only' if not (c.get('first_frame') or c.get('end_frame') or c.get('images')) else ''}"
              f"{' +' + ','.join(c['extra_images']) if c.get('extra_images') else ''} ({w}x{h})")
    for v in variants:
        print(f"  variant {v['name']}: {v['url']} {v.get('resolution', 'default res')} "
              f"steps={v.get('steps', 'default')} turbo={bool(v.get('turbo', False))}")
    if args.dry_run:
        return

    for c in cases:
        for v in variants:
            key = f"{c['name']}/{v['name']}"
            clip = args.out / f"{key}.mp4"
            if clip.is_file() and not args.force:
                print(f"[skip] {key} (exists)")
                continue
            print(f"[run ] {key} ...", flush=True)
            clip.parent.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            try:
                video, entry = _run_one(c, v, compression)
                clip.write_bytes(video)
                print(f"[done] {key} in {entry['generation_seconds']} s -> {clip}")
            except (MinimaxH3Error, requests.RequestException) as e:
                entry = {"status": "error", "error": str(e)[:500],
                         "seconds_before_error": round(time.monotonic() - started, 1)}
                print(f"[FAIL] {key}: {entry['error']}")
            manifest[key] = entry
            args.out.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            _write_index(args.out, cfg, manifest)

    _write_index(args.out, cfg, manifest)
    print(f"\nopen {args.out / 'index.html'}")


if __name__ == "__main__":
    main()

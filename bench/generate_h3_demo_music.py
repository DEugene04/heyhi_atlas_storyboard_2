"""Generate one instrumental ElevenLabs music bed per demo use case.

The same bed is used for the matched and alternate BF16 versions, so their
soundtrack does not confound the visual comparison.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "_storage/three_use_case_demos/bf16_six_videos/music"
PROMPTS = {
    "case1": (
        "Instrumental only, 60 seconds. Warm optimistic educational documentary "
        "underscore for a hands-on innovation management explainer. Gentle marimba, "
        "muted piano, light pizzicato strings, soft brushed percussion, 100 BPM. "
        "Subtle forward momentum through exploration, development, and deployment. "
        "Keep the arrangement sparse and consistent beneath spoken narration. "
        "No singing, spoken words, dramatic hits, or abrupt ending."
    ),
    "case2": (
        "Instrumental only, 60 seconds. Curious, welcoming science museum music for "
        "an Artificial Intelligence Basics lesson. Airy synthesizer pulses, gentle "
        "mallets, soft piano, restrained bass and delicate percussion, 96 BPM. "
        "A sense of discovery without sounding futuristic or ominous. Keep a clear "
        "midrange for speech and a smooth ending. No singing or spoken words."
    ),
    "case3": (
        "Instrumental only, 60 seconds. Calm professional educational presentation "
        "underscore for an innovation governance lesson. Warm piano, soft acoustic "
        "guitar harmonics, subtle strings and very restrained rhythmic pulse, 88 BPM. "
        "Steady and understated below a presenter explaining real source slides. "
        "No singing, spoken words, dramatic swells, or abrupt ending."
    ),
}


def api_key() -> str:
    key = os.environ.get("HEYHI_ELEVENLABS_API_KEY") or os.environ.get("ELEVENLABS_API_KEY")
    if key:
        return key
    env_file = ROOT / ".env"
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = raw.partition("=")
            if sep and name.strip() in {"HEYHI_ELEVENLABS_API_KEY", "ELEVENLABS_API_KEY"}:
                return value.strip().strip('"').strip("'")
    raise RuntimeError("Add HEYHI_ELEVENLABS_API_KEY to the workspace .env")


def generate(case: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / f"{case}_music_v2_5.mp3"
    if destination.is_file() and destination.stat().st_size > 0:
        print(f"Already exists: {destination}")
        return destination
    body = json.dumps({
        "prompt": PROMPTS[case],
        "music_length_ms": 60000,
        "model_id": "music_v2_5",
        "force_instrumental": True,
    }).encode("utf-8")
    request = Request(
        "https://api.elevenlabs.io/v1/music?output_format=mp3_48000_192",
        data=body,
        headers={"xi-api-key": api_key(), "Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=600) as response:
        audio = response.read()
    if len(audio) < 1000:
        raise RuntimeError(f"Music response for {case} was unexpectedly small")
    destination.write_bytes(audio)
    (OUT / f"{case}_prompt.txt").write_text(PROMPTS[case], encoding="utf-8")
    print(f"Saved {destination} ({len(audio)} bytes)")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(PROMPTS), help="One case; default is all")
    args = parser.parse_args()
    for case_id in ((args.case,) if args.case else PROMPTS):
        generate(case_id)

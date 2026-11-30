"""Generate alternate narration in the selected ElevenLabs v4 voice."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from urllib.request import Request, urlopen

from bench.generate_h3_demo_music import api_key


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "_storage/three_use_case_demos/bf16_six_videos"
VOICE_ID = "r1KmysJdVYZjJCm4mL3b"


def generate(name: str, narration: str) -> Path:
    output = BASE / "alternate_voice" / f"{name}.mp3"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file() and output.stat().st_size > 0:
        return output
    request = Request(
        f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE_ID}"
        "?output_format=mp3_44100_128",
        data=json.dumps({
            "text": narration,
            "model_id": "eleven_v4",
            "language_code": "en",
        }).encode("utf-8"),
        headers={"xi-api-key": api_key(), "Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=180) as response:
        content = response.read()
    if len(content) < 1000:
        raise RuntimeError(f"Speech response for {name} was unexpectedly small")
    output.write_bytes(content)
    print(f"Saved {output.name} ({len(content)} bytes)", flush=True)
    return output


if __name__ == "__main__":
    script = json.loads((BASE / "alternate_narration.json").read_text(encoding="utf-8"))
    tasks = [
        (f"{case}_scene{item['scene']}", item["narration"])
        for case, scenes in script.items() for item in scenes
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(generate, *task) for task in tasks]
        for future in as_completed(futures):
            future.result()

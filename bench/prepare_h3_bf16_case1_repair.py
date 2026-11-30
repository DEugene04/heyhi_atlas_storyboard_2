"""Prepare three short, text-free MiniMax shots for case 1 scene 5."""

from __future__ import annotations

from pathlib import Path
import subprocess

from bench.assemble_h3_bf16_six_videos import BASE, H3


OUT = BASE / "repair_case1_scene5"
MOVES = (
    "The small blue-clad explorer pauses by the glowing portal. The teal path pulses gently toward the three circular destinations. Hold the original composition.",
    "The three colored paths light up one at a time. The people and icons remain where they are in the reference image. Use tiny, smooth movements only.",
    "A quiet glow travels along the paths and settles on the right-hand destination. The explorer remains at the left. End on a stable view of the original layout.",
)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    voice = H3 / "elevenlabs_v4" / "case1_scene5.mp3"
    if not voice.is_file():
        raise FileNotFoundError(voice)
    for number, move in enumerate(MOVES, 1):
        start = (number - 1) * 4.0
        wav = OUT / f"shot{number}_voice.wav"
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", str(start), "-t", "5", "-i", str(voice),
            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav),
        ], check=True)
        prompt = (
            "subject_definitions:\n"
            "<Picture 1> is the precise original 2D illustration and composition.\n"
            "<Audio 1> is the English female narrator voice reference.\n\n"
            "summary:\n"
            "A single uninterrupted five-second shot of the clean flat 2D illustration "
            "on a deep navy background. Preserve the original character designs, "
            "positions, paths, colors, and uncluttered blank background from "
            "<Picture 1>. The reference image has no written words; keep it that way "
            "in every frame. Never add signs, labels, captions, titles, letters, "
            "numbers, symbols resembling letters, or logos. "
            f"{move} No camera movement or cuts.\n\n"
            "audio_video_plan:\n"
            "Use <Audio 1> only as a voice and pacing reference. "
            "Do not turn spoken concepts into visible text. "
            "No music or sound effects.\n"
        )
        (OUT / f"shot{number}.txt").write_text(prompt, encoding="utf-8")
    print(f"Prepared {OUT}")


if __name__ == "__main__":
    main()

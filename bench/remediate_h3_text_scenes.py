"""Re-render selected text-hallucination scenes as three short H3 shots."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from bench.assemble_full_h3_demos import H3, CLIP_SECONDS, MAX_SPEECH_SECONDS, duration


TARGETS = (("case1", 2), ("case2", 2))
WORK = H3 / "short_scene_fix"


def run(*args: str) -> None:
    subprocess.run(args, check=True)


def prepare() -> None:
    WORK.mkdir(exist_ok=True)
    for case, scene in TARGETS:
        name = f"{case}_scene{scene}"
        voice = H3 / "elevenlabs_v4" / f"{name}.mp3"
        tempo = max(1.0, duration(voice) / MAX_SPEECH_SECONDS)
        adjusted = WORK / f"{name}_voice.wav"
        run("ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(voice), "-af", f"atempo={tempo:.6f},apad=whole_dur=15.375",
            "-t", "15.375", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
            str(adjusted))
        for shot in range(1, 4):
            ref = WORK / f"{name}_shot{shot}_voice.wav"
            run("ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ss", str((shot - 1) * 5), "-i", str(adjusted),
                "-t", "5.125", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                str(ref))
            if case == "case1":
                motion = (
                    "The researcher leans toward the customer icons and notices a need.",
                    "A single yellow idea card glows gently beside the researcher.",
                    "One existing yellow arrow points toward the glowing doorway.",
                )[shot - 1]
            else:
                motion = (
                    "The existing weather observation cards illuminate one by one.",
                    "A few lights inside the central model pulse subtly.",
                    "The existing arrow flows toward the forecast image on the right.",
                )[shot - 1]
            prompt = (
                "subject_definitions:\n"
                "<Picture 1> is the exact flat educational illustration.\n"
                "<Audio 1> is the supplied English female narration reference.\n\n"
                "summary:\n"
                "One continuous five-second 2D animated shot, locked camera. "
                "Keep the illustrated composition, all character features, icon positions, "
                "deep navy empty space, palette and lighting consistent with <Picture 1>. "
                + motion + " Motion is small and smooth. The navy background remains "
                "empty with no visible words. Existing pictograms remain pictograms. "
                "No titles, labels, captions, letters, numbers, logos, new objects, "
                "camera moves or cuts.\n\n"
                "audio_video_plan:\n"
                "Follow the timing of <Audio 1>. No additional speakers or music.\n"
            )
            (WORK / f"{name}_shot{shot}.txt").write_text(prompt, encoding="utf-8")
    print(f"Prepared short scene references in {WORK}")


def assemble() -> None:
    clean_dir = H3 / "clips_clean"
    clean_dir.mkdir(exist_ok=True)
    for case, scene in TARGETS:
        name = f"{case}_scene{scene}"
        clips = [WORK / "clips" / f"{name}_shot{i}.webm" for i in range(1, 4)]
        for clip in clips:
            if not clip.exists():
                raise FileNotFoundError(clip)
        output = clean_dir / f"{name}.mp4"
        # This model run faded the last ~0.5s of both case2 shots to black.
        # Discard that tail and stretch the clean motion to the original slot.
        def video_filter(index: int) -> str:
            if case == "case2" and index < 2:
                return (f"[{index}:v]trim=duration=4.5,"
                        "setpts=(PTS-STARTPTS)*1.139,fps=24,format=yuv420p"
                        f"[v{index}]")
            return f"[{index}:v]setpts=PTS-STARTPTS,fps=24,format=yuv420p[v{index}]"

        run("ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            *sum((["-i", str(clip)] for clip in clips), []),
            "-filter_complex",
            ";".join(video_filter(i) for i in range(3)) + ";"
            "[v0][v1]xfade=transition=fade:duration=0.125:offset=5.0[x1];"
            "[x1][v2]xfade=transition=fade:duration=0.125:offset=10.0[vout]",
            "-map", "[vout]", "-an", "-t", f"{CLIP_SECONDS:.6f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", str(output))
        print(f"Wrote {output} ({duration(output):.3f}s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "assemble"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        assemble()

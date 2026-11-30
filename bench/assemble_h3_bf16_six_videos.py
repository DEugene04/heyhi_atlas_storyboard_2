"""Assemble the six BF16 H3 demos, preserving the existing Q4 videos."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess

from bench.assemble_full_h3_demos import H3, CLIP_SECONDS, assemble as assemble_five
from bench.align_h3_demo_subtitles import make_srt
from bench.build_case3_h3_presenter import composite_timed, stitch_green
from bench.generate_h3_demo_music import api_key


BASE = H3.parent / "bf16_six_videos"


def run(*args: str, cwd: Path | None = None) -> None:
    subprocess.run(args, check=True, cwd=cwd)


def stitch_three_shots(clips: Path, scene: str) -> None:
    destination = clips / f"{scene}.mp4"
    if destination.is_file():
        return
    shots = [clips / f"{scene}_shot{i}.webm" for i in range(1, 4)]
    for shot in shots:
        if not shot.is_file():
            raise FileNotFoundError(shot)
    run(
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        *sum((["-i", str(shot)] for shot in shots), []),
        "-filter_complex",
        ";".join(
            f"[{i}:v]setpts=PTS-STARTPTS,fps=24,format=yuv420p[v{i}]"
            for i in range(3)
        ) + ";[v0][v1]xfade=transition=fade:duration=0.125:offset=5.0[x1];"
            "[x1][v2]xfade=transition=fade:duration=0.125:offset=10.0[vout]",
        "-map", "[vout]", "-an", "-t", f"{CLIP_SECONDS:.6f}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", str(destination),
    )


def assemble(variant: str, case_id: str) -> Path:
    work = BASE / variant / case_id
    clips = BASE / "clips" / variant / case_id
    work.mkdir(parents=True, exist_ok=True)
    voice_video = work / "voice_only.mp4"
    if case_id in {"case1", "case2"}:
        stitch_three_shots(clips, "scene2")
        if case_id == "case1" and variant == "matched" and all(
            (clips / f"scene5_shot{i}.webm").is_file() for i in range(1, 4)
        ):
            stitch_three_shots(clips, "scene5")
        if variant == "alternate":
            alternate_voice = BASE / "alternate_voice"
            assemble_five(
                case_id, clips_dir=clips, output=voice_video,
                voice_dir=alternate_voice,
            )
            make_srt(
                case_id, api_key(), voice_dir=alternate_voice,
                narration_path=BASE / "alternate_narration.json",
                output=work / "subtitles.srt",
            )
        else:
            assemble_five(case_id, clips_dir=clips, output=voice_video)
            srt_source = H3 / f"{case_id}_subtitles.srt"
            if not srt_source.is_file():
                raise FileNotFoundError(srt_source)
            shutil.copy2(srt_source, work / "subtitles.srt")
    else:
        green = stitch_green(
            clips_dir=clips, include_audio=True,
            output=work / "green_stitched.mp4",
        )
        composite_timed(
            green, audio_path=green, output=voice_video,
            slide_plan=((0.0, 1), (10.0, 3), (50.0, 2)),
            scratch_dir=work,
            track_display=(variant == "alternate"),
        )
        if not (work / "subtitles.srt").is_file():
            raise FileNotFoundError(
                f"Run bench/audit_case3_h3_native_audio.py on {clips} first"
            )

    music = BASE / "music" / f"{case_id}_music_v2_5.mp3"
    if not music.is_file():
        raise FileNotFoundError(music)
    with_music = work / "with_music.mp4"
    audio_filter = (
        "[0:a]aformat=sample_rates=48000:channel_layouts=stereo[voice];"
        "[1:a]aresample=48000,volume=0.10,"
        "afade=t=in:st=0:d=1,afade=t=out:st=58:d=2[music];"
        "[voice][music]amix=inputs=2:duration=first:normalize=0[aout]"
    )
    run(
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(voice_video), "-i", str(music),
        "-filter_complex", audio_filter, "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", "60",
        str(with_music),
    )
    final = work / f"{case_id}_{variant}_bf16_music_subtitled.mp4"
    style = (
        "FontName=Arial,FontSize=19,PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,BorderStyle=1,Outline=2,"
        "Shadow=1,Alignment=2,MarginV=34"
    )
    run(
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", with_music.name,
        "-vf", f"scale=1280:720:flags=lanczos,subtitles=subtitles.srt:force_style='{style}'",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-c:a", "copy", "-movflags", "+faststart", final.name,
        cwd=work,
    )
    print(f"Wrote {final}")
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("matched", "alternate"))
    parser.add_argument("case", choices=("case1", "case2", "case3"))
    args = parser.parse_args()
    assemble(args.variant, args.case)

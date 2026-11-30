"""Assemble two one-minute case 1 styles from short MiniMax-H3 shots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from bench.assemble_full_h3_demos import H3, CLIP_SECONDS, assemble as assemble_five


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "_storage/three_use_case_demos/case1_substyles"
MUSIC = ROOT / "_storage/three_use_case_demos/bf16_six_videos/music/case1_music_v2_5.mp3"


def run(*args: str, cwd: Path | None = None) -> None:
    subprocess.run(args, check=True, cwd=cwd)


def scene_clip(directory: Path, scene: int) -> Path:
    output = directory / f"scene{scene}.mp4"
    shots = [directory / f"scene{scene}_shot{i}.webm" for i in (1, 2, 3)]
    for shot in shots:
        if not shot.is_file():
            raise FileNotFoundError(shot)
    inputs = sum((["-i", str(shot)] for shot in shots), [])
    graph = ";".join(
        f"[{i}:v]trim=duration=4.236111,setpts=PTS-STARTPTS,fps=24,"
        f"scale=1280:720:flags=lanczos,format=yuv420p[v{i}]"
        for i in range(3)
    )
    graph += (
        ";[v0][v1]xfade=transition=fade:duration=0.25:offset=3.986111[x1]"
        ";[x1][v2]xfade=transition=fade:duration=0.25:offset=7.972222[vout]"
    )
    run("ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs,
        "-filter_complex", graph, "-map", "[vout]", "-an",
        "-t", str(CLIP_SECONDS), "-c:v", "libx264", "-preset", "medium",
        "-crf", "18", "-pix_fmt", "yuv420p", str(output))
    return output


def write_titles(directory: Path, output: Path) -> None:
    shots = json.loads((directory / "render_manifest.json").read_text(encoding="utf-8"))["shots"]
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,Arial,27,&H00333333,&H00333333,&H00FFFFFF,&H00FFFFFF,-1,0,0,0,100,100,0,0,1,0,0,7,40,40,75,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    def timestamp(seconds: float) -> str:
        centiseconds = round(seconds * 100)
        return f"0:{centiseconds // 6000:02d}:{centiseconds // 100 % 60:02d}.{centiseconds % 100:02d}"
    events = []
    for index, shot in enumerate(shots):
        start, end = index * 4.0, (index + 1) * 4.0
        title = shot["title"].replace("\\", "").replace("{", "").replace("}", "")
        events.append(f"Dialogue: 0,{timestamp(start)},{timestamp(end)},Title,,0,0,0,,{title}")
    output.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def assemble(style: str) -> Path:
    directory = BASE / style
    clips = directory / "clips"
    work = directory / "final"
    work.mkdir(parents=True, exist_ok=True)
    for scene in range(1, 6):
        scene_clip(clips, scene)
    voice = assemble_five("case1", clips_dir=clips,
                          output=work / "voice_only.mp4")
    subtitles = work / "subtitles.srt"
    shutil.copy2(H3 / "case1_subtitles.srt", subtitles)
    if style == "minimal_v2":
        write_titles(directory, work / "titles.ass")
    music_mix = work / "with_music.mp4"
    graph = (
        "[0:a]aformat=sample_rates=48000:channel_layouts=stereo[voice];"
        "[1:a]aresample=48000,volume=0.10,afade=t=in:st=0:d=1,"
        "afade=t=out:st=58:d=2[music];"
        "[voice][music]amix=inputs=2:duration=first:normalize=0[aout]"
    )
    run("ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(voice), "-i", str(MUSIC),
        "-filter_complex", graph, "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", "60",
        str(music_mix))
    final = work / f"case1_{style}_minimax_h3.mp4"
    subtitle_style = (
        "FontName=Arial,FontSize=13,PrimaryColour=&H00000000,"
        "OutlineColour=&H00FFFFFF,BorderStyle=1,Outline=0,"
        "Shadow=0,Alignment=2,MarginV=20"
    )
    cleanup = (
        "drawbox=x=450:y=540:w=690:h=70:color=white:t=fill:"
        "enable='between(t,24.017,35.955)',"
        if style == "minimal" else ""
    )
    title_filter = ",subtitles=titles.ass" if style == "minimal_v2" else ""
    run("ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", music_mix.name,
        "-vf", cleanup + f"drawbox=x=0:y=600:w=iw:h=120:color=white:t=fill,"
               f"subtitles=subtitles.srt:force_style='{subtitle_style}'{title_filter}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-c:a", "copy", "-movflags", "+faststart", final.name,
        cwd=work)
    print(final)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("style", choices=("minimal", "mascot", "minimal_v2"))
    assemble(parser.parse_args().style)

"""Prepare original, text-free reference art and five-second H3 prompts for case 1."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "_storage/three_use_case_demos/case1_substyles"
LINES = json.loads((ROOT / "_storage/three_use_case_demos/narration.json").read_text(encoding="utf-8"))["case1"]
SCALE = 2
W, H = 1280 * SCALE, 720 * SCALE


def xy(box):
    return tuple(int(v * SCALE) for v in box)


def line(draw, points, color, width=5):
    draw.line([(int(x * SCALE), int(y * SCALE)) for x, y in points], fill=color, width=width * SCALE, joint="curve")


def rr(draw, box, fill, outline=None, width=4, radius=24):
    draw.rounded_rectangle(xy(box), radius=radius * SCALE, fill=fill, outline=outline, width=width * SCALE)


def ellipse(draw, box, fill, outline=None, width=4):
    draw.ellipse(xy(box), fill=fill, outline=outline, width=width * SCALE)


def arrow(draw, x1, y1, x2, y2, color="#242424"):
    line(draw, [(x1, y1), (x2, y2)], color, 5)
    line(draw, [(x2-13, y2-11), (x2, y2), (x2-13, y2+11)], color, 5)


def researcher(draw, x=160, y=440):
    ink = "#202020"
    ellipse(draw, (x-36, y-180, x+36, y-108), "#BF825B", ink)
    rr(draw, (x-43, y-178, x+40, y-152), "#24252A", radius=12)
    rr(draw, (x-54, y-104, x+54, y+66), "#F8A84F", ink, radius=24)
    line(draw, [(x-38,y+55),(x-49,y+137)], ink, 9)
    line(draw, [(x+37,y+55),(x+49,y+137)], ink, 9)
    line(draw, [(x-54,y-71),(x-98,y-5)], ink, 9)
    line(draw, [(x+52,y-69),(x+96,y-8)], ink, 9)
    ellipse(draw, (x-15,y-145,x-9,y-139), ink)
    ellipse(draw, (x+10,y-145,x+16,y-139), ink)
    line(draw, [(x-9,y-122),(x+11,y-122)], ink, 3)


def fox(draw, x=330, y=435):
    """Original coral fox mascot with a teal work vest and striped tail."""
    ink, fur, cream, teal = "#724D49", "#ED986C", "#FFF0DA", "#3EADAF"
    ellipse(draw, (x+55,y-15,x+166,y+78), fur, ink)
    draw.polygon([(int(a*SCALE),int(b*SCALE)) for a,b in ((x+108,y+24),(x+171,y+54),(x+143,y+70))],fill=cream)
    ellipse(draw, (x-56,y+46,x-6,y+143), fur, ink)
    ellipse(draw, (x+9,y+46,x+59,y+143), fur, ink)
    ellipse(draw, (x-77,y-81,x+79,y+91), teal, ink)
    ellipse(draw, (x-93,y-226,x+93,y-66), fur, ink)
    draw.polygon([(int(a*SCALE),int(b*SCALE)) for a,b in ((x-86,y-173),(x-80,y-299),(x-20,y-230))],fill=fur)
    draw.polygon([(int(a*SCALE),int(b*SCALE)) for a,b in ((x+20,y-230),(x+80,y-299),(x+86,y-173))],fill=fur)
    draw.polygon([(int(a*SCALE),int(b*SCALE)) for a,b in ((x-72,y-211),(x-73,y-276),(x-37,y-227))],fill="#F7BEA8")
    draw.polygon([(int(a*SCALE),int(b*SCALE)) for a,b in ((x+37,y-227),(x+73,y-276),(x+72,y-211))],fill="#F7BEA8")
    ellipse(draw, (x-69,y-162,x-32,y-124), "#FFFFFF")
    ellipse(draw, (x+32,y-162,x+69,y-124), "#FFFFFF")
    ellipse(draw, (x-50,y-153,x-34,y-137), "#293C4D")
    ellipse(draw, (x+34,y-153,x+50,y-137), "#293C4D")
    ellipse(draw, (x-58,y-128,x+58,y-75), cream)
    ellipse(draw, (x-10,y-122,x+10,y-107), ink)
    line(draw, [(x-15,y-91),(x,y-83),(x+15,y-91)], ink, 3)
    ellipse(draw, (x-93,y-16,x-53,y+57), fur, ink)
    ellipse(draw, (x+53,y-16,x+93,y+57), fur, ink)
    rr(draw, (x-29,y-45,x+29,y+38), "#D4F3EF", ink, radius=9)


def idea(draw, x, y, fill="#FFC84C"):
    ellipse(draw, (x-37,y-54,x+37,y+23), fill, "#232323")
    rr(draw, (x-19,y+17,x+19,y+40), fill, "#232323", radius=4)
    line(draw, [(x-12,y+47),(x+12,y+47)], "#232323", 4)


def card(draw, x, y, fill="#FFFFFF", icon="circle"):
    rr(draw, (x-90,y-105,x+90,y+105), fill, "#252525", radius=18)
    if icon == "idea":
        idea(draw,x,y)
    elif icon == "gear":
        ellipse(draw,(x-44,y-44,x+44,y+44),"#FFFFFF","#252525",7)
        ellipse(draw,(x-13,y-13,x+13,y+13),"#F9C845","#252525",3)
        for dx,dy in ((-54,0),(54,0),(0,-54),(0,54)):
            rr(draw,(x+dx-12,y+dy-12,x+dx+12,y+dy+12),"#F9C845","#252525",radius=3)
    elif icon == "up":
        line(draw,[(x-42,y+45),(x-8,y+5),(x+15,y+21),(x+50,y-43)],"#222222",7)
        line(draw,[(x+25,y-42),(x+50,y-43),(x+49,y-17)],"#222222",7)
    elif icon == "need":
        ellipse(draw,(x-44,y-30,x+44,y+58),"#FFFFFF","#252525",5)
        line(draw,[(x-17,y-47),(x+15,y-47)],"#252525",5)
        ellipse(draw,(x-18,y+12,x-10,y+20),"#252525")
        ellipse(draw,(x+10,y+12,x+18,y+20),"#252525")
    else:
        ellipse(draw,(x-36,y-36,x+36,y+36),"#8EDBD9","#252525")


def minimal(scene, offset=0):
    im=Image.new("RGB",(W,H),"#FFFFFF")
    d=ImageDraw.Draw(im)
    researcher(d,185+offset,455)
    if scene==1:
        for x,col,icon in ((515,"#FFE2A5","need"),(795,"#FFC84C","idea"),(1075,"#C4EBDD","up")):
            card(d,x,380,col,icon)
        arrow(d,615,380,690,380)
        arrow(d,895,380,970,380)
    elif scene==2:
        card(d,535,365,"#CDEFEA","need")
        card(d,975,365,"#FFE2A5","idea")
        ellipse(d,(652,258,775,381),"#FFFFFF","#1E1E1E",8)
        line(d,[(757,362),(826,431)],"#1E1E1E",14)
        arrow(d,650,486,855,486)
    elif scene==3:
        card(d,555,365,"#FFE2A5","idea")
        card(d,985,365,"#CDEFEA","gear")
        arrow(d,665,365,860,365)
        rr(d,(470,555,1080,578),"#2B2B2B",radius=8)
    elif scene==4:
        card(d,560,365,"#CDEFEA","gear")
        card(d,985,365,"#FFC84C","up")
        arrow(d,665,365,865,365)
        for x,h in ((875,35),(915,60),(955,85)):
            rr(d,(x,575-h,x+25,575),"#F9B845",radius=3)
    else:
        card(d,535,365,"#CDEFEA","up")
        card(d,785,365,"#FFE2A5","gear")
        card(d,1035,365,"#FFC84C","idea")
        line(d,[(455,510),(1130,510)],"#262626",6)
        arrow(d,610,365,680,365)
        arrow(d,860,365,930,365)
    return im.resize((1280,720),Image.Resampling.LANCZOS)


def mascot(scene, offset=0):
    bg=("#DDF4FF","#FFE5EB","#FFF2CA","#D9F2E5","#E4E5FF")[scene-1]
    im=Image.new("RGB",(W,H),bg)
    d=ImageDraw.Draw(im)
    fox(d,345+offset,490)
    if scene==1:
        for x,col,icon in ((745,"#FFF8EB","need"),(970,"#FFF8EB","idea"),(1190,"#FFF8EB","up")):
            card(d,x,380,col,icon)
        arrow(d,825,518,1095,518,"#735565")
    elif scene==2:
        card(d,920,362,"#FFFFFF","need")
        ellipse(d,(548,210,690,352),"#FFFFFF","#7B5362",7)
        line(d,[(670,335),(750,414)],"#7B5362",15)
        idea(d,1100,536)
    elif scene==3:
        card(d,775,370,"#FFFFFF","idea")
        card(d,1065,370,"#FFFFFF","gear")
        arrow(d,865,510,975,510,"#7B5362")
    elif scene==4:
        card(d,815,370,"#FFFFFF","gear")
        card(d,1090,370,"#FFFFFF","up")
        arrow(d,905,510,1000,510,"#7B5362")
    else:
        for x,icon in ((700,"up"),(920,"gear"),(1140,"idea")):
            card(d,x,365,"#FFFFFF",icon)
        line(d,[(625,515),(1240,515)],"#7B5362",5)
    return im.resize((1280,720),Image.Resampling.LANCZOS)


MOTIONS={
    1:("The three opportunity cards gently reveal one after another.","A single idea card rises slightly while the other cards stay still.","The final opportunity card moves a short distance forward."),
    2:("The character looks toward the unmet need icon.","The magnifying glass tips gently toward the need icon.","The idea icon glows softly as the character notices it."),
    3:("The character gestures toward the selected idea.","The gear rotates slightly in place, with no extra parts.","The existing arrow carries the idea toward the prototype."),
    4:("The character points to the completed prototype.","The existing growth icon rises slightly.","The final card shifts forward to show deployment."),
    5:("The character looks across the three portfolio cards.","One card gently comes forward for review.","The cards return to balance and the character gives a small approving gesture."),
}


def main():
    for style in ("minimal","mascot"):
        directory=BASE/style
        (directory/"images").mkdir(parents=True,exist_ok=True)
        (directory/"prompts").mkdir(parents=True,exist_ok=True)
        for item in LINES:
            scene=item["scene"]
            image=(minimal(scene) if style=="minimal" else mascot(scene))
            image.save(directory/"images"/f"scene{scene}.png")
            for shot,motion in enumerate(MOTIONS[scene],1):
                offsets=(0,25,50,25) if style=="mascot" else (0,12,24,12)
                start=(minimal(scene,offsets[shot-1]) if style=="minimal" else mascot(scene,offsets[shot-1]))
                end=(minimal(scene,offsets[shot]) if style=="minimal" else mascot(scene,offsets[shot]))
                start.save(directory/"images"/f"scene{scene}_shot{shot}_start.png")
                end.save(directory/"images"/f"scene{scene}_shot{shot}_end.png")
                style_text=("Clean 2D line illustration on an absolutely still pure white background, flat yellow, aqua, and orange shapes."
                    if style=="minimal" else
                    "Original pastel 2D coral fox mascot with pointed ears, cream muzzle, teal vest and striped tail; simple flat cartoon shapes on an absolutely still solid pastel background.")
                prompt=(
                    "subject_definitions:\n<Picture 1> is the exact start-frame composition and character reference. "
                    "<Audio 1> is a voice timbre reference only.\n\nsummary:\n"
                    "One continuous five-second educational animation shot. " + style_text + " "
                    "Preserve the precise object count, layout, colors, and character identity in <Picture 1>. "
                    + motion + " Only the specified foreground element moves, with very small restrained motion. "
                    "Locked camera. No cuts, zoom, parallax, morphing, added objects, background motion, or style change. "
                    "Absolutely no visible words, letters, numbers, captions, subtitles, labels, or logos.\n\n"
                    "overall_soundscape:\nOne calm English female voice inspired by <Audio 1>. No music or effects.\n"
                )
                (directory/"prompts"/f"scene{scene}_shot{shot}.txt").write_text(prompt,encoding="utf-8")
                fl2va_prompt=(
                    "subject_definitions:\n<Picture 1> is the exact first frame. <Picture 2> is the exact last frame.\n\n"
                    "summary:\nOne continuous five-second flat 2D educational animation. "
                    + style_text + " Animate the existing character moving gently from its position in <Picture 1> "
                    "to its position in <Picture 2>. " + motion + " Keep the diagram, background, colors, "
                    "character identity, and object count unchanged. Use tiny pose and facial movements only. "
                    "No additional characters or objects, no dramatic lighting, shadows, spotlight, camera move, "
                    "morphing, cuts, words, numbers, letters, captions, labels, logos, or subtitles.\n"
                )
                (directory/"prompts"/f"scene{scene}_shot{shot}_fl2va.txt").write_text(fl2va_prompt,encoding="utf-8")
                voice=directory/"voice_refs"/f"scene{scene}_shot{shot}.wav"
                voice.parent.mkdir(parents=True,exist_ok=True)
                if not voice.exists():
                    source=ROOT/"_storage/three_use_case_demos/h3_only/elevenlabs_v4"/f"case1_scene{scene}.mp3"
                    subprocess.run([
                        "ffmpeg","-y","-hide_banner","-loglevel","error",
                        "-ss",str((shot-1)*4),"-i",str(source),
                        "-t","5.125","-af","apad=whole_dur=5.125",
                        "-ar","16000","-ac","1","-c:a","pcm_s16le",str(voice),
                    ],check=True)
    print(BASE)


if __name__=="__main__":
    main()

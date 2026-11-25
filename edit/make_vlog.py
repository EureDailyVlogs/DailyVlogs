#!/usr/bin/env python3
"""Cut a folder of raw vlog clips into one 8-10 minute YouTube video.

Usage: python3 make_vlog.py CLIPS_DIR OUT_DIR [--target SECONDS] [--title TEXT] [--subtitle TEXT]

How it picks footage (it cannot "watch" the clips, so it uses the audio):
  * Each clip is measured second by second for loudness.
  * Every clip gets a share of the target length, proportional to its raw length
    (with a minimum, so short clips still appear).
  * Inside a clip, the loudest (most talking / most action) windows win, and
    neighbouring windows are merged into longer, natural-feeling segments.
  * Segments stay in the order they were filmed.
Then it renders each segment at 1920x1080/30fps, adds a title over the opening
shot, fades between clips, an outro card, and normalises the loudness to the
YouTube standard (-14 LUFS).
"""
import argparse, json, math, os, re, subprocess, sys

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
W, H, FPS = 1920, 1080, 30
K = 1.0  # text scale (H / 1080)
WIN = 6.0          # analysis window (seconds)
MIN_SHARE = 30.0   # every clip gets at least this many seconds (if it is that long)


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw)


def duration(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path]).stdout
    return float(json.loads(out)["format"]["duration"])


def loudness_per_second(path):
    """Return RMS level (dB) for each second of audio."""
    p = subprocess.run(
        ["ffmpeg", "-nostats", "-i", path, "-vn", "-map", "0:a:0", "-af",
         "aresample=16000,asetnsamples=16000,astats=metadata=1:reset=1,"
         "ametadata=print:key=lavfi.astats.Overall.RMS_level", "-f", "null", "-"],
        text=True, capture_output=True)
    vals = []
    for m in re.finditer(r"RMS_level=(-?[\d.]+|-inf)", p.stderr):
        v = m.group(1)
        vals.append(-90.0 if v == "-inf" else float(v))
    return vals


def pick_segments(levels, dur, budget):
    """Choose windows inside one clip totalling ~budget seconds."""
    if budget >= dur - 1:
        return [(0.5, dur - 0.5)]
    n = int(dur // WIN)
    wins = []
    for i in range(n):
        chunk = levels[int(i * WIN): int((i + 1) * WIN)] or [-90]
        # mean loudness, plus a bonus for variation (speech/action vs steady noise)
        mean = sum(chunk) / len(chunk)
        var = sum((c - mean) ** 2 for c in chunk) / len(chunk)
        wins.append((mean + 0.3 * math.sqrt(var), i))
    k = max(1, round(budget / WIN))
    # skip the first/last second-ish window when possible (camera fumbling)
    ranked = sorted(wins, reverse=True)
    chosen = set()
    for _, i in ranked:
        if len(chosen) >= k:
            break
        if n > 4 and i in (0, n - 1):
            continue
        chosen.add(i)
    for _, i in ranked:  # fill up if the edge rule left us short
        if len(chosen) >= k:
            break
        chosen.add(i)
    segs = []
    for i in sorted(chosen):
        s, e = i * WIN, min((i + 1) * WIN, dur)
        if segs and abs(segs[-1][1] - s) < 1e-6:
            segs[-1] = (segs[-1][0], e)
        else:
            segs.append((s, e))
    return segs


def esc(t):
    return t.replace("\\", "\\\\").replace(":", "\\:").replace("'", "’").replace("%", "\\%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips")
    ap.add_argument("out")
    ap.add_argument("--target", type=float, default=540.0, help="seconds of footage (default 9 min)")
    ap.add_argument("--title", default="DAILY VLOG")
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--outro", default="Thanks for watching!")
    ap.add_argument("--res", choices=["1080p", "4k"], default="1080p")
    ap.add_argument("--outro2", default="Like & subscribe for more daily vlogs")
    a = ap.parse_args()
    global W, H, K
    if a.res == "4k":
        W, H, K = 3840, 2160, 2.0

    os.makedirs(a.out, exist_ok=True)
    work = os.path.join(a.out, "parts")
    os.makedirs(work, exist_ok=True)
    clips = sorted(f for f in os.listdir(a.clips) if f.lower().endswith((".mp4", ".mov", ".mkv")))
    info = []
    for f in clips:
        p = os.path.join(a.clips, f)
        d = duration(p)
        print(f"analysing {f} ({d/60:.1f} min)", flush=True)
        info.append({"file": p, "dur": d, "levels": loudness_per_second(p)})

    total = sum(c["dur"] for c in info)
    target = min(a.target, total - len(info))
    # proportional budgets with a floor
    for c in info:
        c["budget"] = min(c["dur"], max(MIN_SHARE, target * c["dur"] / total))
    scale = target / sum(c["budget"] for c in info)
    for c in info:
        c["budget"] = min(c["dur"], c["budget"] * scale)
        c["segs"] = pick_segments(c["levels"], c["dur"], c["budget"])

    plan = []
    for ci, c in enumerate(info):
        for si, (s, e) in enumerate(c["segs"]):
            plan.append({"file": c["file"], "start": s, "end": e, "clip": ci,
                         "first_of_clip": si == 0, "last_of_clip": si == len(c["segs"]) - 1})
    with open(os.path.join(a.out, "edit_plan.json"), "w") as fh:
        json.dump([{k: v for k, v in p.items()} for p in plan], fh, indent=1)
    print(f"plan: {len(plan)} segments, {sum(p['end']-p['start'] for p in plan)/60:.2f} min", flush=True)

    base_v = (f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,"
              f"setsar=1,fps={FPS},format=yuv420p")
    parts = []
    for n, p in enumerate(plan):
        dur = p["end"] - p["start"]
        vf = [base_v]
        af = ["aresample=48000", "aformat=channel_layouts=stereo", "afade=t=in:d=0.05",
              f"afade=t=out:st={max(0, dur-0.05):.3f}:d=0.05"]
        if p["first_of_clip"]:
            vf.append("fade=t=in:d=0.4")
            af[2] = "afade=t=in:d=0.4"
        if p["last_of_clip"]:
            vf.append(f"fade=t=out:st={dur-0.4:.3f}:d=0.4")
            af[3] = f"afade=t=out:st={dur-0.4:.3f}:d=0.4"
        if n == 0:
            # title over the opening shot
            al = "alpha='if(lt(t,0.6),0,if(lt(t,1.2),(t-0.6)/0.6,if(lt(t,4.4),1,if(lt(t,5),(5-t)/0.6,0))))'"
            vf.append(f"drawbox=y=ih*0.62:w=iw:h=ih*0.22:color=black@0.35:t=fill:enable='between(t,0.6,5)'")
            vf.append(f"drawtext=fontfile={FONT_BOLD}:text='{esc(a.title)}':fontsize={int(110*K)}:fontcolor=white:"
                      f"x=(w-text_w)/2:y=h*0.64:{al}:shadowcolor=black@0.6:shadowx={int(3*K)}:shadowy={int(3*K)}")
            if a.subtitle:
                vf.append(f"drawtext=fontfile={FONT}:text='{esc(a.subtitle)}':fontsize={int(52*K)}:fontcolor=white:"
                          f"x=(w-text_w)/2:y=h*0.64+{int(130*K)}:{al}")
        out = os.path.join(work, f"p{n:03d}.mp4")
        if not os.path.exists(out):
            run(["ffmpeg", "-y", "-v", "error", "-ss", f"{p['start']:.3f}", "-t", f"{dur:.3f}", "-i", p["file"],
                 "-map", "0:v:0", "-map", "0:a:0", "-vf", ",".join(vf), "-af", ",".join(af),
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "18" if K > 1 else "19", "-g", "60",
                 "-c:a", "aac", "-b:a", "192k", "-ar", "48000", out + ".tmp.mp4"])
            os.replace(out + ".tmp.mp4", out)
        parts.append(out)
        print(f"rendered {n+1}/{len(plan)}", flush=True)

    outro = os.path.join(work, "outro.mp4")
    run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c=0x111111:s={W}x{H}:r={FPS}:d=6",
         "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "6",
         "-vf", f"drawtext=fontfile={FONT_BOLD}:text='{esc(a.outro)}':fontsize={int(96*K)}:fontcolor=white:x=(w-text_w)/2:y=h/2-{int(110*K)},"
                f"drawtext=fontfile={FONT}:text='{esc(a.outro2)}':fontsize={int(54*K)}:fontcolor=0xdddddd:x=(w-text_w)/2:y=h/2+{int(30*K)},"
                "fade=t=in:d=0.6,fade=t=out:st=5.2:d=0.8,format=yuv420p",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-g", "60", "-c:a", "aac", "-b:a", "192k", outro])
    parts.append(outro)

    lst = os.path.join(work, "list.txt")
    with open(lst, "w") as fh:
        fh.writelines(f"file '{os.path.abspath(x)}'\n" for x in parts)
    joined = os.path.join(work, "joined.mp4")
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", joined])
    final = os.path.join(a.out, "daily_vlog_final.mp4")
    run(["ffmpeg", "-y", "-v", "error", "-i", joined, "-c:v", "copy",
         "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", "48000", "-c:a", "aac", "-b:a", "192k",
         "-movflags", "+faststart", final])
    print(f"done: {final} ({duration(final)/60:.2f} min)")


if __name__ == "__main__":
    main()

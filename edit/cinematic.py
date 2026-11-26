#!/usr/bin/env python3
"""Cinematic music-video style edit of raw vlog clips.

Usage: python3 cinematic.py CLIPS_DIR OUT_DIR MUSIC1 [MUSIC2 ...] [--title ..] [--subtitle ..] [--credit ..]

  * Original audio is dropped; the music tracks are crossfaded into one bed.
  * Cuts land on musical beats (librosa beat tracking): longer shots in the
    calm opening, quicker cuts once the music builds.
  * Shots are picked from every clip in filmed order, preferring sharp,
    colourful, moving frames and avoiding near-duplicate consecutive shots.
  * Film look: contrast S-curve, teal shadows / warm highlights, slight
    desaturation, vignette, 2.39:1 letterbox, fade in from black, title,
    end card with the music credit.
"""
import argparse, json, os, subprocess
import numpy as np
import cv2
import librosa

W, H, FPS = 1920, 1080, 30
BAR = round((H - W / 2.39) / 2)          # letterbox bar height
FONT_THIN = "/usr/share/fonts/opentype/inter/InterDisplay-ExtraLight.otf"
FONT_LIGHT = "/usr/share/fonts/opentype/inter/Inter-Light.otf"
END_CARD = 5.0


def run(cmd):
    subprocess.run(cmd, check=True)


def duration(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", p],
                         check=True, capture_output=True, text=True).stdout
    return float(json.loads(out)["format"]["duration"])


def esc(t):
    return t.replace("\\", "\\\\").replace(":", "\\:").replace("'", "’").replace("%", "\\%")


# ---------------------------------------------------------------- music
def build_music(tracks, out):
    if len(tracks) == 1:
        fc = "[0:a]loudnorm=I=-14:TP=-1.5[a]"
    else:
        chain, prev = [], "[0:a]"
        for i in range(1, len(tracks)):
            lab = f"[x{i}]"
            chain.append(f"{prev}[{i}:a]acrossfade=d=4:c1=tri:c2=tri{lab}")
            prev = lab
        fc = ";".join(chain) + f";{prev}loudnorm=I=-14:TP=-1.5[a]"
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for t in tracks:
        cmd += ["-i", t]
    run(cmd + ["-filter_complex", fc, "-map", "[a]", "-ar", "48000", "-ac", "2", out])


PACE = {"chopped": (3.2, 1.8, 1.1, 5.0), "slow": (7.5, 2.5, 3.5, 10.0)}  # calm len, drop when intense, min, max


def cut_points(bed, pace="chopped"):
    calm, drop, min_len, max_len = PACE[pace]
    y, sr = librosa.load(bed, sr=22050, mono=True)
    T = len(y) / sr
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    beats = np.asarray(beats)
    # energy curve to know where the music "builds"
    rms = librosa.feature.rms(y=y)[0]
    rt = librosa.times_like(rms, sr=sr)
    level = np.interp(np.arange(0, T, 0.5), rt, rms)
    level = np.convolve(level, np.ones(16) / 16, mode="same")
    lo, hi = np.percentile(level, 20), np.percentile(level, 90)

    def target(t):
        e = np.clip((level[min(int(t * 2), len(level) - 1)] - lo) / (hi - lo + 1e-9), 0, 1)
        return calm - drop * e        # longer shots while calm, shorter as the music builds

    end = T - END_CARD
    cuts = [0.0]
    first = beats[np.argmin(np.abs(beats - 7.5))] if len(beats) else 7.5
    cuts.append(float(max(first, 6.5)))
    while True:
        want = cuts[-1] + target(cuts[-1])
        if want > end - 1.5:
            break
        cand = beats[(beats > cuts[-1] + min_len) & (beats < end - 1.2)]
        if len(cand) == 0:
            break
        cuts.append(float(cand[np.argmin(np.abs(cand - want))]))
    cuts.append(end)
    i = 1
    while i < len(cuts):                      # no shot longer than ~7 s
        if cuts[i] - cuts[i - 1] > max_len and i > 1:
            mid = (cuts[i] + cuts[i - 1]) / 2
            cand = beats[(beats > cuts[i - 1] + min_len) & (beats < cuts[i] - min_len)]
            cuts.insert(i, float(cand[np.argmin(np.abs(cand - mid))]) if len(cand) else mid)
        else:
            i += 1
    print(f"music {T/60:.2f} min, tempo {float(np.atleast_1d(tempo)[0]):.0f} bpm, {len(cuts)-1} shots", flush=True)
    return T, cuts


# ---------------------------------------------------------------- footage analysis
def analyse(path):
    """Sample keyframes (~1/s) and score them."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-skip_frame", "nokey", "-i", path, "-map", "0:v:0",
                          "-vf", "showinfo,scale=160:90", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw, err = p.communicate()
    times = []
    for line in err.decode(errors="ignore").splitlines():
        if "pts_time:" in line:
            times.append(float(line.split("pts_time:")[1].split()[0]))
    n = len(raw) // (160 * 90 * 3)
    frames = np.frombuffer(raw[: n * 160 * 90 * 3], np.uint8).reshape(n, 90, 160, 3)
    times = times[:n] if len(times) >= n else list(np.arange(n, dtype=float))
    feats, prev = [], None
    for t, f in zip(times, frames):
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        sharp = cv2.Laplacian(g, cv2.CV_64F).var()
        r, gg, b = [f[..., i].astype(float) for i in range(3)]
        rg, yb = r - gg, 0.5 * (r + gg) - b
        colour = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
        motion = 0.0 if prev is None else float(np.abs(g.astype(float) - prev).mean())
        hist = cv2.calcHist([f], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).flatten()
        hist /= hist.sum() + 1e-9
        feats.append({"t": t, "sharp": sharp, "colour": colour, "motion": motion,
                      "bright": float(g.mean()), "hist": hist})
        prev = g.astype(float)
    return feats


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def choose_shots(clips, lengths):
    allf = [f for c in clips for f in c["feats"]]
    zs, zc, zm = z([f["sharp"] for f in allf]), z([f["colour"] for f in allf]), z([np.log1p(f["motion"]) for f in allf])
    for f, a, b, c in zip(allf, zs, zc, zm):
        f["score"] = a + 0.7 * b + 0.4 * c - (3 if f["bright"] < 35 or f["bright"] > 230 else 0)

    N, avg = len(lengths), float(np.mean(lengths))
    w = np.array([c["dur"] ** 0.6 for c in clips])
    cap = np.array([max(1, int(c["dur"] / (avg * 1.25))) for c in clips])
    n = np.minimum(cap, np.maximum(1, np.round(N * w / w.sum()))).astype(int)
    while n.sum() < N:                      # hand leftovers to clips with room
        room = np.where(n < cap)[0]
        if len(room) == 0:
            break
        i = room[np.argmax((w[room] / w.sum()) * N - n[room])]
        n[i] += 1
    while n.sum() > N:
        n[np.argmax(n)] -= 1

    shots, k, prev_hist = [], 0, None
    for c, cnt in zip(clips, n):
        if cnt == 0:
            continue
        span = c["dur"] - 1.0
        win = span / cnt
        for j in range(cnt):
            if k >= N:
                break
            L = lengths[k]
            a, b = 0.5 + j * win, 0.5 + (j + 1) * win
            cands = [f for f in c["feats"] if a <= f["t"] and f["t"] + L <= min(b, c["dur"] - 0.3) + 0.01]
            if not cands:
                start = min(a, max(0.0, c["dur"] - L - 0.3))
            else:
                def s(f):
                    sim = 0.0 if prev_hist is None else float(np.minimum(f["hist"], prev_hist).sum())
                    return f["score"] - (2.0 if sim > 0.85 else 0)
                best = max(cands, key=s)
                start, prev_hist = best["t"], best["hist"]
            shots.append({"file": c["file"], "start": float(start), "len": float(L),
                          "long_clip": c["dur"] > 60})
            k += 1
    return shots


# ---------------------------------------------------------------- render
GRADE = ("eq=contrast=1.04:saturation=0.88:brightness=0.005,"
         "format=gbrp,colorbalance=rs=-0.02:gs=0.0:bs=0.03:rm=0.04:gm=0.01:bm=-0.04:rh=0.05:gh=0.02:bh=-0.04,"
         "curves=master='0/0.035 0.25/0.24 0.5/0.52 0.75/0.79 1/0.97',format=yuv420p,vignette=angle=PI/6,"
         f"drawbox=x=0:y=0:w=iw:h={BAR}:color=black:t=fill,drawbox=x=0:y=ih-{BAR}:w=iw:h={BAR}:color=black:t=fill")

# framing: 4K source -> 1080p output lets us punch in without losing detail
FRAMING = {
    "wide": f"scale={W}:{H}:flags=bicubic",
    "road": f"crop=iw*0.6:ih*0.6:iw*0.2:ih*0.02,scale={W}:{H}:flags=bicubic",   # windshield / horizon
    "tight": f"crop=iw*0.62:ih*0.62:iw*0.19:ih*0.16,scale={W}:{H}:flags=bicubic",
}
SLOW = 0.6   # slow-motion speed factor



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips")
    ap.add_argument("out")
    ap.add_argument("music", nargs="+")
    ap.add_argument("--title", default="D A I L Y    V L O G")
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--credit", default="")
    ap.add_argument("--pace", choices=list(PACE), default="chopped")
    ap.add_argument("--no-zoom", action="store_true", help="no punch-in crops")
    ap.add_argument("--no-slowmo", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    work = os.path.join(a.out, "shots")
    os.makedirs(work, exist_ok=True)

    bed = os.path.join(a.out, "music_bed.wav")
    build_music(a.music, bed)
    T, cuts = cut_points(bed, a.pace)
    fr = [round(t * FPS) for t in cuts]
    frames = [fr[i + 1] - fr[i] for i in range(len(fr) - 1)]
    lengths = [f / FPS for f in frames]

    clips = []
    for f in sorted(os.listdir(a.clips)):
        if f.lower().endswith((".mp4", ".mov")):
            p = os.path.join(a.clips, f)
            print(f"analysing {f}", flush=True)
            clips.append({"file": p, "dur": duration(p), "feats": analyse(p)})
    shots = choose_shots(clips, lengths)
    pattern = ["wide", "PUNCH", "wide", "wide", "PUNCH", "wide"]
    for i, s in enumerate(shots):
        f = pattern[i % len(pattern)] if i > 0 else "wide"
        s["frame"] = "wide" if a.no_zoom else ("road" if s["long_clip"] else "tight") if f == "PUNCH" else "wide"
        # slow-mo on calm, longer shots (about every third one), never the title shot
        s["speed"] = 1.0 if a.no_slowmo else SLOW if (i > 0 and lengths[i] >= 2.8 and i % 4 == 1) else 1.0
    with open(os.path.join(a.out, "shot_list.json"), "w") as fh:
        json.dump([dict(s, at=cuts[i]) for i, s in enumerate(shots)], fh, indent=1)

    parts = []
    for i, (s, nf) in enumerate(zip(shots, frames)):
        vf = [FRAMING[s["frame"]]]
        if s["speed"] < 1:
            vf.append(f"minterpolate=fps={FPS/s['speed']:.0f}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir,"
                      f"setpts=PTS/{s['speed']}")
        vf.append(GRADE)
        if i == 0:
            vf.append("fade=t=in:d=1.5")
            al = "alpha='if(lt(t,1.5),0,if(lt(t,2.7),(t-1.5)/1.2,if(lt(t,5.2),1,if(lt(t,6.2),(6.2-t),0))))'"
            vf.append(f"drawtext=fontfile={FONT_THIN}:text='{esc(a.title)}':fontsize=92:fontcolor=white:"
                      f"x=(w-text_w)/2:y=(h-text_h)/2-30:{al}")
            if a.subtitle:
                vf.append(f"drawtext=fontfile={FONT_LIGHT}:text='{esc(a.subtitle)}':fontsize=30:fontcolor=white@0.85:"
                          f"x=(w-text_w)/2:y=(h)/2+50:{al}")
        if i == len(shots) - 1:
            vf.append(f"fade=t=out:st={nf/FPS-1.2:.3f}:d=1.2")
        out = os.path.join(work, f"s{i:03d}.mp4")
        if not os.path.exists(out):
            run(["ffmpeg", "-y", "-v", "error", "-ss", f"{s['start']:.3f}", "-i", s["file"], "-an",
                 "-vf", f"fps={FPS}," + ",".join(vf) + f",setpts=N/({FPS}*TB)", "-frames:v", str(nf),
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-g", "60", "-pix_fmt", "yuv420p",
                 out + ".tmp.mp4"])
            os.replace(out + ".tmp.mp4", out)
        parts.append(out)
        print(f"shot {i+1}/{len(shots)}", flush=True)

    end = os.path.join(work, "end.mp4")
    al = f"alpha='if(lt(t,0.8),0,if(lt(t,1.8),t-0.8,if(lt(t,{END_CARD-1.2}),1,max(0,({END_CARD-0.2}-t)))))'"
    vf = (f"drawtext=fontfile={FONT_THIN}:text='T H A N K S    F O R    W A T C H I N G':fontsize=60:"
          f"fontcolor=white:x=(w-text_w)/2:y=(h-text_h)/2-20:{al}")
    if a.credit:
        vf += (f",drawtext=fontfile={FONT_LIGHT}:text='{esc(a.credit)}':fontsize=24:fontcolor=white@0.6:"
               f"x=(w-text_w)/2:y=h/2+60:{al}")
    nf_end = round(T * FPS) - fr[-1]
    run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:r={FPS}",
         "-vf", vf + ",format=yuv420p", "-frames:v", str(nf_end),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-g", "60", end])
    parts.append(end)

    lst = os.path.join(work, "list.txt")
    with open(lst, "w") as fh:
        fh.writelines(f"file '{os.path.abspath(p)}'\n" for p in parts)
    joined = os.path.join(work, "joined.mp4")
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", joined])
    final = os.path.join(a.out, "cinematic_master.mp4")
    run(["ffmpeg", "-y", "-v", "error", "-i", joined, "-i", bed, "-map", "0:v", "-map", "1:a",
         "-c:v", "copy", "-af", f"afade=t=in:d=1,afade=t=out:st={T-6:.2f}:d=6",
         "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", final])
    print(f"done: {final} ({duration(final)/60:.2f} min)", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Make a 1280x720 YouTube thumbnail from a photo.

Usage: python3 thumbnail.py PHOTO OUT.jpg --crop X Y W H [--title ..] [--subtitle ..]
The crop box (in source pixels) should be 16:9. Applies the same warm cinematic
grade as cinematic.py, a top gradient for legibility, and bold title text.
"""
import argparse, subprocess, tempfile, os
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BLACK = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"
BOLD = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"
GRADE = ("eq=contrast=1.08:saturation=1.0:brightness=0.0,format=gbrp,"
         "colorbalance=rs=-0.02:bs=0.03:rm=0.03:bm=-0.03:rh=0.04:gh=0.015:bh=-0.03,"
         "curves=master='0/0.03 0.25/0.23 0.5/0.51 0.75/0.8 1/0.98',vignette=angle=PI/5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("out")
    ap.add_argument("--crop", nargs=4, type=int, required=True, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--title", default="DAILY VLOG")
    ap.add_argument("--subtitle", default="CINEMATIC DRIVE")
    ap.add_argument("--title-size", type=int, default=150)
    ap.add_argument("--4k", dest="uhd", action="store_true", help="3840x2160 output")
    a = ap.parse_args()
    k = 3 if a.uhd else 1
    OW, OH = 1280 * k, 720 * k
    x, y, w, h = a.crop
    tmp = os.path.join(tempfile.mkdtemp(), "graded.png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.photo, "-vf",
                    f"crop={w}:{h}:{x}:{y},scale={OW}:{OH}:flags=lanczos,{GRADE}", "-frames:v", "1", tmp], check=True)
    img = Image.open(tmp).convert("RGBA")
    W, H = img.size

    # dark gradient across the top for text legibility
    grad = Image.new("L", (1, H))
    for j in range(H):
        grad.putpixel((0, j), int(190 * max(0.0, 1 - j / (H * 0.5)) ** 1.6))
    shade = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    shade.putalpha(grad.resize((W, H)))
    img = Image.alpha_composite(img, shade)

    def text_layer(txt, font, y, fill, spacing=0):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        widths = [d.textlength(c, font=font) for c in txt]
        total = sum(widths) + spacing * (len(txt) - 1)
        cx = (W - total) / 2
        for c, cw in zip(txt, widths):
            d.text((cx, y), c, font=font, fill=fill)
            cx += cw + spacing
        return layer

    title_font = ImageFont.truetype(BLACK, a.title_size * k)
    sub_font = ImageFont.truetype(BOLD, 40 * k)
    title = text_layer(a.title, title_font, 40 * k, (255, 255, 255, 255), spacing=4 * k)
    shadow = text_layer(a.title, title_font, 46 * k, (0, 0, 0, 200), spacing=4 * k).filter(ImageFilter.GaussianBlur(8 * k))
    img = Image.alpha_composite(img, shadow)
    img = Image.alpha_composite(img, title)

    # red accent bar under the title, then optional spaced subtitle
    bottom = 40 * k + title_font.getbbox(a.title)[3]
    bar_y = bottom + 22 * k
    if a.subtitle:
        sub = text_layer(a.subtitle, sub_font, bar_y + 17 * k, (255, 255, 255, 240), spacing=12 * k)
        sub_sh = text_layer(a.subtitle, sub_font, bar_y + 20 * k, (0, 0, 0, 200), spacing=12 * k).filter(ImageFilter.GaussianBlur(4 * k))
        img = Image.alpha_composite(img, sub_sh)
        img = Image.alpha_composite(img, sub)
    d = ImageDraw.Draw(img)
    d.rectangle([(W / 2 - 90 * k, bar_y), (W / 2 + 90 * k, bar_y + 7 * k)], fill=(220, 30, 40, 255))

    img = img.convert("RGB").filter(ImageFilter.UnsharpMask(radius=2 * k, percent=40, threshold=2)) if k > 1 else img.convert("RGB")
    img.save(a.out, quality=93)
    print("saved", a.out, img.size)


if __name__ == "__main__":
    main()

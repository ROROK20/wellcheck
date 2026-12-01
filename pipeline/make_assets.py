"""Build WellCheck's static share/icon assets from blocks.json.

Usage: python make_assets.py DOCS_DIR
Writes DOCS_DIR/og.png (1200x630), favicon-32.png, apple-touch-icon.png.
Block-level only: reads paths and categories, never counts.
"""
import json, re, sys
from pathlib import Path as P

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, FancyBboxPatch
from matplotlib.collections import PathCollection
from matplotlib import font_manager as fm
from PIL import Image, ImageDraw

DOCS = P(sys.argv[1])
d = json.loads((DOCS / "blocks.json").read_text())
cols = d["cols"]
ci, di = cols.index("cat"), cols.index("d")

INK, MUTE, BAND = "#14202b", "#4f5b66", "#0b3a57"
COL = {"split": "#e66100", "disagree": "#1f68c1", "gap": "#c4489a", "agree_wells": "#a9b0b7", "agree_public": "#e6eaee"}

TOK = re.compile(r"[MLZ]|-?\d+(?:\.\d+)?")


def svg_path(s):
    verts, codes, cmd, buf = [], [], None, []
    for t in TOK.findall(s):
        if t in "MLZ":
            cmd = t
            if t == "Z":
                verts.append((0, 0)); codes.append(Path.CLOSEPOLY)
            continue
        buf.append(float(t))
        if len(buf) == 2:
            verts.append(tuple(buf)); codes.append(Path.MOVETO if cmd == "M" else Path.LINETO)
            if cmd == "M":
                cmd = "L"
            buf = []
    return Path(verts, codes)


def font(*names):
    for n in names:
        for f in fm.findSystemFonts():
            if P(f).name == n:
                return fm.FontProperties(fname=f)
    return fm.FontProperties(family="DejaVu Sans")


REG = font("Arial.ttf", "Helvetica.ttc")
BOLD = font("Arial Bold.ttf", "Arial Black.ttf")

W, H = 1200, 630
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
fig.patch.set_facecolor("white")

# map on the right
ax = fig.add_axes([0.515, 0.07, 0.47, 0.86])
ax.set_xlim(-8, d["w"] + 8); ax.set_ylim(d["h"] + 8, -8); ax.set_aspect("equal"); ax.axis("off")
ax.add_patch(PathPatch(svg_path(d["county"]), facecolor="#fbfcfd", edgecolor="#7d8894", lw=0.8))
paths = [svg_path(r[di]) for r in d["blocks"]]
ax.add_collection(PathCollection(paths, facecolors=[COL.get(r[ci], COL["agree_public"]) for r in d["blocks"]], edgecolors="white", linewidths=0.25))
ax.add_patch(PathPatch(svg_path(d["cws"]), facecolor="none", edgecolor=INK, lw=0.5, alpha=0.7))

# text on the left
t = fig.text
fig.add_artist(FancyBboxPatch((0.045, 0.835), 0.032, 0.061, boxstyle="round,pad=0,rounding_size=0.008", transform=fig.transFigure, fc=BAND, ec="none"))
t(0.0605, 0.866, "●", fontproperties=BOLD, fontsize=13, color="white", ha="center", va="center")
t(0.088, 0.866, "WellCheck", fontproperties=BOLD, fontsize=25, color=INK, va="center")
t(0.045, 0.765, "GASTON COUNTY, NORTH CAROLINA", fontproperties=BOLD, fontsize=13.5, color=MUTE, va="center")
t(0.045, 0.70, "Finding the homes on\nuntested private wells", fontproperties=BOLD, fontsize=37, color=INK, va="top", linespacing=1.12)
t(0.045, 0.43, "9,837", fontproperties=BOLD, fontsize=46, color="#b34700", va="top")
t(0.045, 0.30, "likely-well homes sit in census blocks\nsplit by the edge of a public water\nservice area, where block maps can't\ntell which houses are on wells.", fontproperties=REG, fontsize=17, color=INK, va="top", linespacing=1.3)
y = 0.075
x = 0.045
for c, lab in [("split", "Split block"), ("disagree", "EPA label disagrees"), ("gap", "Map gap")]:
    fig.add_artist(FancyBboxPatch((x, y - 0.012), 0.016, 0.03, boxstyle="round,pad=0,rounding_size=0.004", transform=fig.transFigure, fc=COL[c], ec="none"))
    tx = t(x + 0.022, y + 0.003, lab, fontproperties=REG, fontsize=13, color=MUTE, va="center")
    fig.canvas.draw()
    x = fig.transFigure.inverted().transform(tx.get_window_extent().corners()[-1])[0] + 0.022
t(0.98, 0.03, "Student prototype · data as of Nov 30, 2026 · rorok20.github.io/wellcheck", fontproperties=REG, fontsize=11.5, color=MUTE, ha="right", va="bottom")
fig.add_artist(plt.Rectangle((0, 0.985), 1, 0.015, transform=fig.transFigure, fc=BAND, ec="none"))
LOGO = None  # placed after icons are drawn

# icons: same mark as favicon.svg (navy rounded square, white drop, orange dot), drawn at 8x then downsampled
def icon(size, out, pad_bg=False):
    S = size * 8
    im = Image.new("RGBA", (S, S), (255, 255, 255, 255 if pad_bg else 0))
    dr = ImageDraw.Draw(im)
    r = 0 if pad_bg else int(S * 7 / 32)
    dr.rounded_rectangle([0, 0, S - 1, S - 1], radius=r, fill=BAND)
    k = S / 32
    dr.ellipse([9 * k, 11.8 * k, 23 * k, 25.8 * k], fill="white")
    dr.polygon([(16 * k, 6 * k), (9.6 * k, 16.5 * k), (22.4 * k, 16.5 * k)], fill="white")
    dr.ellipse([(20.5 - 3.6) * k, (22.5 - 3.6) * k, (20.5 + 3.6) * k, (22.5 + 3.6) * k], fill="#e66100")
    im.resize((size, size), Image.LANCZOS).save(DOCS / out, optimize=True)


icon(32, "favicon-32.png")
icon(180, "apple-touch-icon.png", pad_bg=True)
icon(40, "_logo40.png")
logo = Image.open(DOCS / "_logo40.png"); (DOCS / "_logo40.png").unlink()
import numpy as np
fig.figimage(np.asarray(logo), xo=int(0.045 * W), yo=int(0.866 * H - 20), zorder=5)
fig.savefig(DOCS / "og.png", dpi=100, facecolor="white")
plt.close(fig)
Image.open(DOCS / "og.png").convert("RGB").save(DOCS / "og.png", optimize=True)
print("wrote og.png, favicon-32.png, apple-touch-icon.png")

"""Draws docs/figures/early_pipeline.png: the early-phase pipeline of this repository (25 Nov - 5 Dec 2026)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
W, H = 20, 10.4
fig, ax = plt.subplots(figsize=(W, H), dpi=110); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
INK, MUTED = "#1f2430", "#5b6170"
BLUE, BLUE_E = "#e8f0fb", "#3a6fb5"; GREEN, GREEN_E = "#e7f5ec", "#2e8a57"; SAND, SAND_E = "#fbf3e4", "#b07a1e"; GREY, GREY_E = "#f2f3f5", "#8a8f99"
def box(x, y, w, h, title, body, fc, ec, tsize=12.5, bsize=10.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc, ec=ec, lw=1.8))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=tsize, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.78, body, ha="center", va="top", fontsize=bsize, color=MUTED, linespacing=1.35)
def arrow(x0, y0, x1, y1, color=INK):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18, lw=1.8, color=color))
ax.text(0.3, H - 0.35, "ROGII Wellbore curve tracing: early-phase pipeline (public LB 0.3365 -> 0.6663, 25 Nov - 5 Dec 2026)", fontsize=19, weight="bold", color=INK, va="top")
ax.text(0.3, H - 0.95, "Segmentation by the host's public U-Net; everything after the probability map is ours (src/). Final team solution: see final_architecture.png.", fontsize=11.5, color=MUTED, va="top")
# Row A: best pipeline
ax.text(0.3, 8.75, "A. Best early pipeline (kernel rogii2-crows-ridge, public LB 0.6663)", fontsize=13.5, weight="bold", color=GREEN_E)
yA, hA = 5.95, 2.5
box(0.3, yA, 2.6, hA, "Scanned well log", "~1,000 px wide,\nup to ~100,000 rows;\nimage tiles", GREY, GREY_E)
box(3.35, yA, 2.75, hA, "Host U-Net", "public baseline weights\n(src/host.py)\n-> curve probability\nmap per well", BLUE, BLUE_E)
box(6.55, yA, 3.0, hA, "Points", "mask (prob >= 0.4)\n-> skeleton\n+ row-wise probability\nridge (recovers points)", GREEN, GREEN_E)
box(10.0, yA, 3.0, hA, "Colour layers", "skeleton colours in Lab,\nk-means palette\n-> every point gets\nan ink-colour layer", GREEN, GREEN_E)
box(13.45, yA, 3.0, hA, "Row-wise curves", "anisotropic join inside\neach layer (few px across,\nmany rows along depth);\none point per row", GREEN, GREEN_E)
box(16.9, yA, 2.8, hA, "Curve filter", "LightGBM keep/drop,\n26 curve features\n(src/curve_feats.py),\nkeep >= 0.15", GREEN, GREEN_E)
for x0, x1 in [(2.9, 3.35), (6.1, 6.55), (9.55, 10.0), (13.0, 13.45), (16.45, 16.9)]: arrow(x0, yA + hA / 2, x1, yA + hA / 2)
# Row B: earlier versions
ax.text(0.3, 5.25, "B. Earlier versions (all on the public LB)", fontsize=13.5, weight="bold", color=SAND_E)
yB, hB = 2.75, 2.15
box(0.3, yB, 4.4, hB, "CPU per-pixel LightGBM", "colour, contrast, run-length features\n-> mask -> linking\n0.310 - 0.337 (11 h per run)", SAND, SAND_E)
box(5.0, yB, 3.6, hB, "Host U-Net, unchanged", "host's own linking\n0.4161", GREY, GREY_E)
box(8.9, yB, 4.6, hB, "Host U-Net + window-tour linking", "skeleton graph per 1,600-row window,\nstraightest continuation at junctions\n0.6168", SAND, SAND_E)
box(13.8, yB, 5.9, hB, "Colour rows + filter (A without the ridge)", "0.6317 (first run), 0.6474 (tuned thresholds\non saved test maps); adding the ridge: 0.6663\n(local prediction +0.021, LB +0.019)", SAND, SAND_E)
for x0, x1 in [(4.7, 5.0), (8.6, 8.9), (13.5, 13.8)]: arrow(x0, yB + hB / 2, x1, yB + hB / 2)
# Validation
box(0.3, 0.2, 19.4, 2.2, "Validation and the key finding", "official Curve-PQ metric on two fixed sets of 40 b12 wells (val40 for tuning, hold40 for checking); hold40 ranked every submitted variant set like the LB\n"
    "hold40: host mask + our linking 0.589 | host mask + perfect grouping 0.849 | true mask + perfect grouping 0.914  ->  the score is lost in grouping, not segmentation\n"
    "true curves never go up (functions of depth) and touching curves differ in ink colour ~87 % of the time  ->  colour layers + row-wise extraction", GREY, GREY_E, tsize=12, bsize=10.5)
fig.savefig("docs/figures/early_pipeline.png", bbox_inches="tight", facecolor="white"); print("saved")

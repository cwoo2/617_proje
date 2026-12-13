"""Generate figs/architecture.png: CNN layer flow for the presentation.

Shape labels sit above conv / maxpool / FC blobs: the complete tensor
shape leaving that layer.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

os.makedirs("figs", exist_ok=True)

INK = "#222222"
STYLES = {
    "conv": ("#dcebf5", "#0072b2"),
    "bn": ("#eeeeee", "#777777"),
    "relu": ("#ddf0e9", "#009e73"),
    "pool": ("#fdebd2", "#dd7700"),
    "head": ("#efe3f5", "#7b3294"),
    "input": ("#d9dee6", "#33415c"),
}
BANDS = ["#eef4fa", "#fdf3e3", "#eef7f1"]


def blob(ax, x, y, w, h, kind, lines, shape=None, fs_main=15.5, fs_sub=12):
    face, edge = STYLES[kind]
    ax.add_patch(
        FancyBboxPatch(
            (x, y - h / 2), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.22",
            facecolor=face, edgecolor=edge, lw=2.2,
        )
    )
    if shape and len(lines) == 1:
        ax.text(x + w / 2, y + h * 0.2, lines[0], ha="center", va="center",
                fontsize=fs_main, fontweight="bold", color=INK)
        ax.text(x + w / 2, y - h * 0.24, shape, ha="center", va="center",
                fontsize=11.5, fontweight="bold", color="#00557f")
    elif shape:
        ax.text(x + w / 2, y + h * 0.27, lines[0], ha="center", va="center",
                fontsize=fs_main, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h * 0.0, lines[1], ha="center", va="center",
                fontsize=fs_sub, color=INK)
        fs_shape = 10.5 if len(shape) > 11 else 11.5
        ax.text(x + w / 2, y - h * 0.29, shape, ha="center", va="center",
                fontsize=fs_shape, fontweight="bold", color="#00557f")
    elif len(lines) == 1:
        fs = 13 if len(lines[0]) > 7 else fs_main
        ax.text(x + w / 2, y, lines[0], ha="center", va="center",
                fontsize=fs, fontweight="bold", color=INK)
    else:
        ax.text(x + w / 2, y + h * 0.18, lines[0], ha="center", va="center",
                fontsize=fs_main, fontweight="bold", color=INK)
        ax.text(x + w / 2, y - h * 0.24, lines[1], ha="center", va="center",
                fontsize=fs_sub, color=INK)


def arrow(ax, p1, p2):
    ax.add_patch(
        FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=22,
                        lw=2.2, color=INK)
    )


def elbow(ax, p1, p2):
    """Right-angle path: down, left, down into target top."""
    mid_y = (p1[1] + p2[1]) / 2
    ax.plot([p1[0], p1[0], p2[0]], [p1[1], mid_y, mid_y], color=INK, lw=2.2)
    arrow(ax, (p2[0], mid_y), p2)


fig, ax = plt.subplots(figsize=(12, 5.1))
ax.set_xlim(0, 23.0)
ax.set_ylim(0, 8.9)
ax.axis("off")
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)

# (band_x1, cy, stage label, [(kind, w, lines, out_shape_or_None), ...])
ROWS = [
    (18.6, 7.3, "Stage 1",
     [("input", 2.3, ["Input", "64x3x96x96"], None),
      ("conv", 2.5, ["Conv 3x3", "3->32"], "64x32x94x94"),
      ("bn", 2.9, ["BatchNorm"], None),
      ("relu", 1.9, ["ReLU"], None),
      ("pool", 2.6, ["MaxPool", "2x2"], "64x32x47x47")]),
    (16.4, 4.3, "Stage 2",
     [("conv", 2.5, ["Conv 3x3", "32->64"], "64x64x45x45"),
      ("bn", 2.9, ["BatchNorm"], None),
      ("relu", 1.9, ["ReLU"], None),
      ("pool", 2.6, ["MaxPool", "2x2"], "64x64x22x22")]),
    (22.2, 1.3, "Stage 3",
     [("conv", 2.5, ["Conv 3x3", "64->128"], "64x128x20x20"),
      ("bn", 2.9, ["BatchNorm"], None),
      ("relu", 1.9, ["ReLU"], None),
      ("pool", 2.6, ["MaxPool", "2x2"], "64x128x10x10"),
      ("head", 2.1, ["AvgPool"], None),
      ("head", 1.7, ["FC"], "64x10")]),
]

prev_pool_bottom = None
for band_i, (x1, cy, stage, nodes) in enumerate(ROWS):
    nodes_end = 0.3 + 1.75 + sum(w for _, w, _, _ in nodes) + 0.62 * (len(nodes) - 1)
    x1 = nodes_end + 0.55
    ax.add_patch(
        FancyBboxPatch(
            (0.3, cy - 1.35), x1 - 0.3, 2.7,
            boxstyle="round,pad=0.02,rounding_size=0.3",
            facecolor=BANDS[band_i], edgecolor="none",
        )
    )
    ax.text(0.55, cy + 1.08, stage, fontsize=13, fontweight="bold",
            color="#555555", ha="left", va="center")

    x = 0.3 + 1.75
    centers = []
    for kind, w, lines, out_shape in nodes:
        blob(ax, x, cy, w, 1.7, kind, lines, shape=out_shape)
        centers.append((x, w))
        x += w + 0.62
    for (bx, bw), (nx, nw) in zip(centers, centers[1:]):
        arrow(ax, (bx + bw + 0.04, cy), (nx - 0.04, cy))

    if prev_pool_bottom is not None:
        first_x, first_w = centers[0]
        elbow(ax, prev_pool_bottom, (first_x + first_w / 2, cy + 0.88))
    if band_i < 2:  # next stage starts from this row's pool blob
        px, pw = centers[-1]
        prev_pool_bottom = (px + pw / 2, cy - 0.85)

fig.savefig("figs/architecture.png", dpi=200, facecolor="white")
plt.close(fig)
print("wrote figs/architecture.png")

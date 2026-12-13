"""Generate the five 'math' visuals for the presentation -> figs/math_*.png"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

os.makedirs("figs", exist_ok=True)

INK = "#222222"
EDGE = "#9a9a9a"
FACE = "#f4f4f4"
ACCENT = "#dd7700"
ACCENT_FILL = "#fde3a7"
BLUE = "#0072b2"


def draw_grid(ax, x, y_top, vals, cell=0.62, hl=(), accent=(), circle=None, fs=19):
    """Draw numeric grid with top-left at (x, y_top). Returns centers dict."""
    centers = {}
    for r, row in enumerate(vals):
        for c, v in enumerate(row):
            gx, gy = x + c * cell, y_top - (r + 1) * cell
            face = ACCENT_FILL if (r, c) in accent else FACE
            edge = ACCENT if (r, c) in accent or (r, c) in hl else EDGE
            lw = 3.2 if (r, c) in accent or (r, c) in hl else 1.2
            ax.add_patch(
                Rectangle((gx, gy), cell, cell, facecolor=face, edgecolor=edge, lw=lw)
            )
            ax.text(
                gx + cell / 2, gy + cell / 2, str(v), ha="center", va="center",
                fontsize=fs, color=INK,
            )
            centers[(r, c)] = (gx + cell / 2, gy + cell / 2)
    if circle is not None:
        cx, cy = centers[circle]
        ax.add_patch(
            Circle((cx, cy), cell * 0.62, fill=False, edgecolor=BLUE, lw=3.2)
        )
    return centers


def ghost(ax, x, y_top, r, c, cell=0.62):
    ax.add_patch(
        Rectangle(
            (x + c * cell, y_top - (r + 3) * cell), 3 * cell, 3 * cell,
            fill=False, edgecolor=EDGE, lw=1.4, linestyle=(0, (4, 3)),
        )
    )


def label(ax, x, y, text, fs=17, bold=True):
    ax.text(x, y, text, fontsize=fs, fontweight="bold" if bold else "normal",
            color=INK, ha="center", va="center")


def caption(ax, x, y, text):
    ax.text(x, y, text, fontsize=15, style="italic", color=INK,
            ha="center", va="center")


def arrow(ax, p1, p2, color=INK):
    ax.add_patch(
        FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=26,
                        lw=2.4, color=color)
    )


def new_ax(xlim, ylim):
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    return fig, ax


# ---------------------------------------------------------------- conv forward
inp = [[1, 2, 0, 3, 1], [0, 4, 2, 1, 2], [3, 1, 5, 2, 0], [2, 0, 1, 4, 3], [1, 2, 3, 0, 2]]
ker = [[1, 0, -1], [1, 1, 0], [0, 2, 1]]
out00 = sum(inp[i][j] * ker[i][j] for i in range(3) for j in range(3))
assert out00 == 12

fig, ax = new_ax((0, 12.8), (0, 6.4))
draw_grid(ax, 0.6, 5.6, inp, hl={(r, c) for r in range(3) for c in range(3)})
ghost(ax, 0.6, 5.6, 0, 1)
ghost(ax, 0.6, 5.6, 1, 1)
draw_grid(ax, 5.6, 5.6, ker)
draw_grid(ax, 9.6, 5.6, [[out00, "?", "?"], ["?", "?", "?"], ["?", "?", "?"]],
          accent={(0, 0)})
arrow(ax, (4.0, 4.4), (5.4, 4.4))
arrow(ax, (7.6, 4.4), (9.4, 4.4))
label(ax, 2.15, 6.05, "input 5x5")
label(ax, 6.53, 6.05, "kernel 3x3")
label(ax, 10.53, 6.05, "output 3x3")
caption(ax, 6.4, 0.85, "one output = weighted sum of one patch; slide the kernel over the input")
fig.savefig("figs/math_conv_forward.png", dpi=200, facecolor="white")
plt.close(fig)

# ------------------------------------------------------------- conv backward
gout = [[2, 1, 0], [1, -1, 2], [0, 1, 1]]
gw = [[sum(gout[i][j] * inp[i + p][j + q] for i in range(3) for j in range(3))
       for q in range(3)] for p in range(3)]
assert gw[0][0] == 10

fig, ax = new_ax((0, 12.8), (0, 6.4))
draw_grid(ax, 0.6, 5.6, gout, accent={(0, 0)})
draw_grid(ax, 4.6, 5.6, inp, hl={(r, c) for r in range(3) for c in range(3)})
ghost(ax, 4.6, 5.6, 2, 2)
draw_grid(ax, 9.6, 5.6, gw, accent={(0, 0)})
arrow(ax, (2.6, 4.4), (4.4, 4.4))
arrow(ax, (7.9, 4.4), (9.4, 4.4))
label(ax, 1.53, 6.05, "grad_output")
label(ax, 6.15, 6.05, "input")
label(ax, 10.53, 6.05, "grad_weight")
caption(ax, 6.4, 0.85, "each weight gradient sums grad_output x input over every position (a correlation)")
fig.savefig("figs/math_conv_backward.png", dpi=200, facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------------- relu
fig = plt.figure(figsize=(12, 4.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1])
ax = fig.add_subplot(gs[0])
xs = [i / 20 for i in range(-60, 61)]
ax.plot(xs, [max(0.0, x) for x in xs], color=BLUE, lw=4)
ax.axhline(0, color=EDGE, lw=1.2)
ax.axvline(0, color=EDGE, lw=1.2)
ax.axvspan(-3, 0, color="#999999", alpha=0.18)
ax.plot([0], [0], "o", color=ACCENT, ms=11, zorder=5)
ax.annotate("x > 0: unchanged", (1.1, 1.55), fontsize=16, color=INK)
ax.annotate("x <= 0: becomes 0", (-2.9, 0.45), fontsize=16, color=INK)
ax.set_xlim(-3.2, 3.2)
ax.set_ylim(-0.7, 3.2)
ax.set_xlabel("input x", fontsize=15)
ax.set_ylabel("output", fontsize=15)
ax.tick_params(labelsize=13)
for spine in ax.spines.values():
    spine.set_color(EDGE)

ax2 = fig.add_subplot(gs[1])
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 6)
ax2.axis("off")
vals_in = [-2, 3, -1, 5]
vals_out = [0, 3, 0, 5]
for c, (a, b) in enumerate(zip(vals_in, vals_out)):
    ax2.add_patch(Rectangle((0.4 + c * 1.55, 3.4), 1.3, 1.3,
                            facecolor=FACE, edgecolor=EDGE, lw=1.6))
    ax2.text(0.4 + c * 1.55 + 0.65, 4.05, str(a), ha="center", va="center",
             fontsize=22, color=INK)
    ax2.add_patch(Rectangle((0.4 + c * 1.55, 1.2), 1.3, 1.3,
                            facecolor=ACCENT_FILL if b != 0 else FACE,
                            edgecolor=ACCENT if b != 0 else EDGE, lw=2.2))
    ax2.text(0.4 + c * 1.55 + 0.65, 1.85, str(b), ha="center", va="center",
             fontsize=22, color=INK)
    arrow(ax2, (0.4 + c * 1.55 + 0.65, 3.3), (0.4 + c * 1.55 + 0.65, 2.65))
label(ax2, 3.45, 5.15, "each element independently")
ax2.text(0.08, 4.05, "in", fontsize=15, fontweight="bold", color=INK,
         ha="center", va="center", rotation=90)
ax2.text(0.08, 1.85, "out", fontsize=15, fontweight="bold", color=INK,
         ha="center", va="center", rotation=90)
fig.text(0.5, 0.03,
         "backward: gradient passes only where input > 0 (the output carries the mask)",
         fontsize=16, style="italic", color=INK, ha="center")
fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.20, wspace=0.25)
fig.savefig("figs/math_relu.png", dpi=200, facecolor="white")
plt.close(fig)

# ------------------------------------------------------------- maxpool fwd
mp_in = [[3, 7, 2, 5], [8, 1, 4, 6], [2, 9, 3, 1], [4, 5, 8, 7]]
mp_out = [[8, 6], [9, 8]]

fig, ax = new_ax((0, 9.6), (0, 6.2))
draw_grid(ax, 0.7, 5.4, mp_in,
          hl={(0, 0), (0, 1), (1, 0), (1, 1)}, accent={(1, 0)}, circle=(1, 0))
draw_grid(ax, 6.4, 5.4, mp_out, accent={(0, 0)})
arrow(ax, (3.8, 4.2), (6.2, 4.2))
label(ax, 1.94, 5.85, "input 4x4")
label(ax, 7.02, 5.85, "output 2x2")
caption(ax, 4.8, 0.75, "each output = max of its 2x2 window (stride 2, windows don't overlap)")
fig.savefig("figs/math_maxpool_forward.png", dpi=200, facecolor="white")
plt.close(fig)

# ------------------------------------------------------------- maxpool bwd
mp_gout = [[5, 2], [3, 4]]
mp_gin = [[0, 0, 0, 0], [5, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]

fig, ax = new_ax((0, 13.2), (0, 6.4))
draw_grid(ax, 0.6, 5.6, mp_gout, accent={(0, 0)})
draw_grid(ax, 4.6, 5.6, mp_in,
          hl={(0, 0), (0, 1), (1, 0), (1, 1)}, accent={(1, 0)}, circle=(1, 0))
draw_grid(ax, 9.6, 5.6, mp_gin, accent={(1, 0)})
arrow(ax, (2.0, 4.6), (4.4, 4.6))
arrow(ax, (7.2, 4.6), (9.4, 4.6))
label(ax, 1.22, 6.05, "grad_output")
label(ax, 5.84, 6.05, "saved input")
label(ax, 10.84, 6.05, "grad_input")
caption(ax, 6.6, 0.85, "gradient flows only into the argmax cell; everything else gets 0")
fig.savefig("figs/math_maxpool_backward.png", dpi=200, facecolor="white")
plt.close(fig)

print("wrote figs/math_*.png")

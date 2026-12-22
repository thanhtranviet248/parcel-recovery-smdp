"""State-machine figure of the parcel journey (docs/figures/state_machine.*)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})
INK, BLUE, ORANGE, GREY = "#1f2933", "#1f5f99", "#b34700", "#5b6670"
fig, ax = plt.subplots(figsize=(11, 6.3))
ax.set(xlim=(0, 110), ylim=(0, 63))
ax.axis("off")

ax.add_patch(FancyBboxPatch((49.5, 9), 59.5, 49.5, boxstyle="round,pad=0,rounding_size=1.2",
                            fc="#f3f5f7", ec="none", zorder=0))
ax.text(51, 55.8, "Part optimised by the decision model", color=GREY, fontsize=9.5, va="center")


def box(x, y, w, h, title, sub="", final=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc="white", ec=INK, lw=1.3, zorder=3))
    if final:
        ax.add_patch(FancyBboxPatch((x + .6, y + .6), w - 1.2, h - 1.2, boxstyle="round,pad=0,rounding_size=.7",
                                    fc="none", ec=INK, lw=.8, zorder=4))
    ax.text(x + w / 2, y + h / 2 + (1.5 if sub else 0), title, ha="center", va="center", fontsize=10.5, weight="bold", color=INK, zorder=5)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.8, sub, ha="center", va="center", fontsize=9, color=INK, zorder=5)


def arrow(a, b, color, text="", at=None, dashed=False, rad=0.0, ha="center"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=1.5, color=color, zorder=2,
                                 ls=(0, (5, 3)) if dashed else "-", connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
    if text:
        ax.text(*at, text, color=color, fontsize=9, ha=ha, va="center", linespacing=1.3, zorder=6)


box(1, 31, 15, 9, "Order placed")
box(23, 31, 14, 9, "In transit", "to station")
box(53, 31, 24, 9, "At station (n, a)", "choose one action daily")
box(93, 31, 14, 9, "Delivered", final=True)
box(79, 12, 15, 9, "Pickup point")
box(53, 12, 14, 9, "Returned", final=True)

arrow((16, 35.5), (23, 35.5), BLUE, "ship", (19.2, 37.5))
arrow((37, 35.5), (53, 35.5), BLUE, "arrive\nn = 0, a = 0", (43.2, 38.8))
arrow((77, 35.5), (93, 35.5), BLUE, "Wait: delivered\np(n, a)", (84.7, 32.2))
# reattempt success, above
arrow((76, 40), (99, 40), ORANGE, "Reattempt: delivered\nq(n, a)", (95, 48.5), True, -.25)
# self-loops
arrow((56.5, 40), (60, 40), BLUE, "Wait: not delivered\na + 1", (59.3, 47.2), False, -2.2)
arrow((70, 40), (73.5, 40), ORANGE, "Reattempt: failed\nn + 1, a = 0", (75.8, 47.2), True, -2.2)
# redirect and return
arrow((71, 31), (84, 21), ORANGE, "Redirect", (79, 26.6), True, 0, "left")
arrow((60, 31), (60, 21), ORANGE, "Return", (59, 26), True, 0, "right")
arrow((79, 16.5), (67, 16.5), ORANGE, "not collected", (73, 18.4), True)
arrow((91, 21), (99, 31), ORANGE, "collected\nu(n, a)", (97, 25), True, 0, "left")

ax.text(30, 28, "Probability of arriving\nrises with time waited", ha="center", va="top", fontsize=9, color=GREY, linespacing=1.3)
ax.text(1, 17.5, "n   failed attempts so far\na   days since the last event", fontsize=9, color=INK, va="center", linespacing=1.6)
for y, c, d, t in ((4.6, BLUE, False, "Timing observed in JD.com records"), (1.4, ORANGE, True, "Assumed: not in JD.com records")):
    ax.plot([1, 7], [y, y], color=c, lw=1.6, ls=(0, (5, 3)) if d else "-")
    ax.text(8.5, y, t, fontsize=9, va="center", color=INK)
ax.add_patch(FancyBboxPatch((49.5, 0.6), 5, 4, boxstyle="round,pad=0,rounding_size=.6", fc="white", ec=INK, lw=1.1))
ax.add_patch(FancyBboxPatch((50, 1.1), 4, 3, boxstyle="round,pad=0,rounding_size=.4", fc="none", ec=INK, lw=.7))
ax.text(56, 2.6, "Final state", fontsize=9, va="center", color=INK)

out = Path(__file__).resolve().parents[1] / "docs" / "figures"
out.mkdir(parents=True, exist_ok=True)
for ext in ("svg", "pdf", "png"):
    fig.savefig(out / f"state_machine.{ext}", dpi=200, bbox_inches="tight", facecolor="white")

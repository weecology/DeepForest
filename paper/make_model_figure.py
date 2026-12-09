"""Two-panel JOSS figure: previous vs new prebuilt tree and bird detectors.

All values are copied from the Hugging Face pull requests that add the new weights:
  Trees: https://huggingface.co/weecology/deepforest-tree/discussions/7
         MillionTrees TreeBoxes v0.25 test, F1 at IoU 0.4, macro-averaged over sources.
         The out-of-distribution "new" value is a separate checkpoint trained with the same
         recipe but with whole sources held out (not the released weights).
  Birds: https://huggingface.co/weecology/deepforest-bird/discussions/7
         150 Everglades 2026 drone photos not used in training (16,769 birds), F1 for finding
         birds (a bird is found when a detection's center falls inside its label), by
         predict_tile patch size.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PREV, NEW = "#f47230", "#257de0"  # reference palette slots 2 and 1
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

tree = {
    "labels": ["Within-distribution", "Out-of-distribution*"],
    "prev": [0.503, 0.638],
    "new": [0.767, 0.816],
    "xlabel": "MillionTrees test split",
    "title": "a  Trees: deepforest-tree",
    "sub": "NEON ResNet-50  \u2192  MillionTrees fine-tuned ResNet-50",
    "prev_name": "Previous release (NEON, ResNet-50)",
    "new_name": "New release (MillionTrees fine-tuned, ResNet-50)",
}
bird = {
    "labels": ["400", "800", "1200", "1600", "2400", "3200"],
    "prev": [0.34, 0.57, 0.72, 0.76, 0.65, 0.50],
    "new": [0.88, 0.87, 0.87, 0.87, 0.85, 0.73],
    "xlabel": "predict_tile patch size (px)",
    "title": "b  Birds: deepforest-bird",
    "sub": "ResNet-50  \u2192  DINOv3 ViT-L",
    "prev_name": "Previous release (ResNet-50)",
    "new_name": "New release (DINOv3 ViT-L)",
}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
                     "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True,
                         gridspec_kw={"width_ratios": [1, 1], "wspace": 0.06})

W = 0.38
for ax, d in zip(axes, (tree, bird)):
    x = np.arange(len(d["labels"]))
    hatch_new = ["", "//"] if d is tree else [""] * len(x)
    for xi, p, n, h in zip(x, d["prev"], d["new"], hatch_new):
        ax.bar(xi - W / 2 - 0.01, p, W, color=PREV, edgecolor="white", linewidth=0)
        ax.bar(xi + W / 2 + 0.01, n, W, color=NEW, hatch=h, edgecolor="white", linewidth=0)
        ax.text(xi - W / 2 - 0.01, p + 0.015, f"{p:.2f}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
        ax.text(xi + W / 2 + 0.01, n + 0.015, f"{n:.2f}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
    ax.set_xticks(x, d["labels"])
    ax.set_xlabel(d["xlabel"])
    ax.set_title(d["title"], loc="left", fontsize=11, fontweight="bold", pad=18)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(axis="both", length=0)
    ax.text(0, 1.02, d["sub"], transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom")
axes[0].set_ylabel("F1")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=PREV, label="Previous release"), Patch(color=NEW, label="New release")],
           loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=9.5, handlelength=1.2)
fig.text(0.06, -0.06,
         "*Same training recipe with whole sources held out; not the released weights.",
         fontsize=8, color=MUTED)
fig.savefig("model_improvements.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig("model_improvements.pdf", bbox_inches="tight", facecolor="white")
print("saved")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

OUTPUT = Path("results/figures/paper_filtering_comparison.png")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

STAGES = [
    "Stage 1\n(Deduplication)",
    "Stage 2\n(Title Screening)",
    "Stage 3\n(Abstract Screening)",
]

DATA = {
    "Gold Standard": [3597,  645,  76],
    "GPT-5.0":       [3910,  162,  31],
    "Gemini-3.0":    [2925, 2014, 336],
    "Sonnet-4.5":    [3822, 3151, 252],
    "Mistral-Med-3": [3355, 1988,  46],
}

COLORS = {
    "Gold Standard": "#1f77b4",
    "GPT-5.0":       "#ff7f0e",
    "Gemini-3.0":    "#2ca02c",
    "Sonnet-4.5":    "#d62728",
    "Mistral-Med-3": "#9467bd",
}

n_bars    = len(DATA)
bar_width = 0.15
x         = np.arange(len(STAGES))

fig, ax = plt.subplots(figsize=(14, 7))
fig.patch.set_facecolor("white")
ax.set_facecolor("#f8f8f8")
ax.yaxis.grid(True, linestyle="--", color="#cccccc", linewidth=0.8, zorder=0)
ax.set_axisbelow(True)

for i, (label, values) in enumerate(DATA.items()):
    offset = (i - n_bars / 2 + 0.5) * bar_width
    bars = ax.bar(x + offset, values, width=bar_width, color=COLORS[label],
                  zorder=3, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 25,
                f"{val:,}", ha="center", va="bottom",
                fontsize=8, fontweight="bold", color="#333333")

ax.set_xticks(x)
ax.set_xticklabels(STAGES, fontsize=12)
ax.set_ylabel("Number of Papers Retained", fontsize=12)
ax.set_title(
    "Systematic Review Screening — Paper Counts Across Stages\n"
    "(Neonatal Mortality in India; Gold Standard B = 76 papers)",
    fontsize=13, fontweight="bold", pad=16,
)
ax.set_ylim(0, ax.get_ylim()[1] * 1.14)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

patches = [mpatches.Patch(color=COLORS[k], label=k) for k in DATA]
ax.legend(handles=patches, fontsize=10, frameon=True,
          loc="upper right", framealpha=0.9, edgecolor="#cccccc")

plt.tight_layout()
fig.savefig(OUTPUT, dpi=180, bbox_inches="tight")
plt.close(fig)
print(f"Saved → {OUTPUT}")

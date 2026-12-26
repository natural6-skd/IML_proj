"""Plot B2 impurity importance and training distributions of its top four features."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common.data_loader import ROOT, load_data
from traditional.explore import COLORS
from .morphology import groups


def main():
    results = ROOT / "results"
    out = results / "figures"
    out.mkdir(exist_ok=True)
    record = json.loads((results / "B2_shape_val.json").read_text(encoding="utf8"))
    imp = record["settings"]["importance"]
    top = sorted(imp, key=imp.get, reverse=True)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    names = top[:12][::-1]
    bars = ax.barh(names, [100 * imp[n] for n in names], color="#26647b")
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set(xlabel="Share of total impurity decrease (%)", title="B2   /   Top 12 of 34 features")
    ax.margins(x=.12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "B2_importance.png", dpi=150)
    plt.close(fig)

    X, y = load_data()[:2]
    columns = {n: col for labels, data in groups(X).values() for n, col in zip(labels, data.T)}
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, name in zip(axes.flat, top[:4]):
        for c, color in enumerate(COLORS):
            x = np.sort(columns[name][y == c])
            ax.step(x, np.arange(1, len(x)+1)/len(x), where="post",
                    color=color, lw=1.8, label=f"Class {c}")
        ax.set(title=name, ylim=(0, 1.02))
        ax.grid(alpha=.18)
    axes[0, 0].legend(fontsize=8)
    fig.supylabel("Cumulative fraction within class")
    fig.suptitle("B2   /   Training distributions of the four leading features")
    fig.savefig(out / "B2_distributions.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

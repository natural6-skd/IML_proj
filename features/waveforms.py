"""Training waveforms and B1 validation errors, using the team color scheme."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common.data_loader import ROOT, load_data
from traditional.explore import COLORS


def main():
    X, y, V, v, _, _, ids, val_ids, _ = load_data(return_ids=True)
    results = ROOT / "results"
    out = results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    pred = np.loadtxt(results / "predictions/B1_stats_val.csv", delimiter=",",
                      skiprows=1, dtype=int)
    np.testing.assert_array_equal(pred[:, :2], np.column_stack((val_ids, v)))
    rng = np.random.default_rng(42)
    groups = [(X, ids, y == c, c, f"Train  /  class {c}") for c in range(4)]
    groups += [(V, val_ids, (v == 1) & (pred[:, 2] == p), 1,
                f"Val  /  1 predicted as {p}") for p in (1, 0)]
    fig, axes = plt.subplots(6, 3, figsize=(11, 9), sharex=True, sharey=True)
    for row, (signals, keys, mask, c, label) in zip(axes, groups):
        for ax, i in zip(row, rng.choice(np.flatnonzero(mask), 3, replace=False)):
            ax.plot(signals[i], color=COLORS[c], lw=1.45)
            ax.set(xlim=(0, 204), ylim=(-.05, 1.08), xticks=[0, 50, 100, 150, 204],
                   yticks=[0, .5, 1])
            ax.grid(alpha=.16)
            ax.spines[["top", "right"]].set_visible(False)
            ax.text(.98, .91, f"ID {keys[i]}", transform=ax.transAxes, ha="right",
                    va="top", fontsize=8, color="#45566a", backgroundcolor="white")
        row[0].text(-.12, .5, label, transform=row[0].transAxes, ha="right",
                    va="center", color=COLORS[c], weight="bold", fontsize=10)
    fig.subplots_adjust(left=.21, right=.98, top=.92, bottom=.08, hspace=.25, wspace=.12)
    fig.text(.025, .956, "B1   /   Heartbeat waveforms", size=16, weight="bold")
    fig.text(.98, .956, "Random examples per group   ·   seed 42", ha="right", color="#45566a")
    fig.text(.59, .022, "Sample index", ha="center")
    fig.savefig(out / "B1_waveforms.png", dpi=140)


if __name__ == "__main__":
    main()

"""Day 3 figures. Requires B3 predictions, no retraining."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from common.data_loader import ROOT, load_data
from common.metrics import evaluate
from common.split import SEED
from traditional.explore import COLORS, OUT, save
from .morphology import groups
from .padding import trailing
from .run import HAND


def handmade(X):
    data = groups(X)
    return np.column_stack([data[k][1] for k in HAND])


def projection(X, V, v, ids):
    path = OUT / "pca_ids.csv"
    idx = np.random.default_rng(SEED).choice(len(V), size=3000, replace=False)
    if path.exists():
        chosen = np.loadtxt(path, skiprows=1, dtype=int, ndmin=1)
        if len(np.unique(chosen)) != 3000 or len(chosen) != 3000 or not np.isin(chosen, ids).all():
            raise ValueError("Expected 3000 unique validation IDs")
        lookup = {key: i for i, key in enumerate(ids)}
        idx = np.array([lookup[key] for key in chosen])
    else:
        np.savetxt(path, ids[idx], fmt="%d", header="id", comments="")
    scale = StandardScaler()
    train = scale.fit_transform(handmade(X))
    pca = PCA(n_components=2, random_state=SEED).fit(train)
    points = pca.transform(scale.transform(handmade(V[idx])))
    ratios = pca.explained_variance_ratio_
    print("PCA", ratios)
    fig, ax = plt.subplots(figsize=(7, 5))
    for c, color in enumerate(COLORS):
        z = points[v[idx] == c]
        ax.scatter(z[:, 0], z[:, 1], s=8, alpha=.5, color=color, label=f"Class {c}")
    ax.set(xlabel=f"PC1 ({ratios[0]:.1%})", ylabel=f"PC2 ({ratios[1]:.1%})",
           title="Handcrafted features / validation samples")
    ax.legend()
    save(fig, "pca_handcrafted")


def zero_plot(X, y):
    counts = trailing(X)
    fig, axes = plt.subplots(4, 1, figsize=(8, 6), sharex=True, sharey=True)
    for c, ax in enumerate(axes):
        a = counts[y == c]
        print(c, "train quartiles", np.percentile(a, [25, 50, 75]))
        ax.hist(a, bins=np.arange(-.5, 206, 4), weights=np.full(len(a), 100/len(a)),
                color=COLORS[c], rwidth=.93)
        ax.set(xlim=(-1, 206), ylabel=f"Class {c}")
        ax.text(.98, .74, f"Median {np.median(a):g}", ha="right", transform=ax.transAxes)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("Trailing zeros   /   % of training class per four-count bin")
    axes[-1].set_xlabel("Consecutive zeros at the end of the waveform")
    save(fig, "B6_zeros")


def cases(V, v, ids, path, split):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=int)
    if data.shape != (len(v), 3) or not np.array_equal(np.sort(data[:, 0]), np.sort(ids)):
        raise ValueError("Prediction IDs must match the full selected split")
    order = np.argsort(data[:, 0])
    data = data[order[np.searchsorted(data[order, 0], ids)]]
    np.testing.assert_array_equal(data[:, :2], np.column_stack((ids, v)))
    pred = data[:, 2]
    cm = np.array(evaluate(v, pred)["confusion_matrix"])
    np.fill_diagonal(cm, 0)
    a, b = np.unravel_index(cm.argmax(), cm.shape)
    errors = np.flatnonzero((v == a) & (pred == b))
    if not len(errors):
        raise ValueError("No errors to illustrate")
    zeros = trailing(V)
    errors = errors[np.argsort(zeros[errors], kind="stable")]
    n = min(3, len(errors))
    rows = errors
    if len(errors) > 3:
        rows = errors[np.rint(np.array([.25, .50, .75]) * (len(errors)-1)).astype(int)]
    fig, axes = plt.subplots(n, 3, figsize=(11, 2*n+.8), sharex=True, sharey=True, squeeze=False)
    fig.suptitle(f"{path.stem}   /   {a} → {b} accounts for {len(errors)} of {cm.sum()} errors")
    for row, i in zip(axes, rows):
        for ax, c, is_error in zip(row, [a, a, b], [False, True, False]):
            j = i
            if not is_error:
                pool = np.flatnonzero((v == c) & (pred == c))
                if not len(pool):
                    ax.set_title(f"No correct class {c} examples")
                    continue
                j = pool[np.argmin(np.sum((V[pool] - V[i])**2, axis=1))]
            print(ids[j], v[j], pred[j], zeros[j])
            ax.plot(V[j], color=COLORS[c], lw=1.5)
            ax.set(title=f"{c} → {pred[j]}   ·   ID {ids[j]}   ·   {zeros[j]} zeros",
                   xlim=(0, 204), ylim=(-.05, 1.08), xticks=[0, 50, 100, 150, 204])
            ax.grid(alpha=.18)
            ax.spines[["top", "right"]].set_visible(False)
            if is_error:
                ax.set_facecolor("#fff5e6")
    fig.supxlabel("Sample index")
    fig.supylabel("Amplitude")
    model = path.stem.removesuffix(f"_{split}")
    save(fig, f"cases_{model}_{split}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-predictions", type=Path,
                        help="Only after team approval: plot an existing final test prediction CSV.")
    args = parser.parse_args()
    X, y, V, v, T, t, _, ids, test_ids = load_data(return_ids=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.test_predictions:
        cases(T, t, test_ids, args.test_predictions, "test")
        return
    zero_plot(X, y)
    projection(X, V, v, ids)
    cases(V, v, ids, ROOT / "results/predictions/B3_combined_val.csv", "val")


if __name__ == "__main__":
    main()

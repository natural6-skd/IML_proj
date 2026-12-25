"""运行 python -m traditional.explore。只使用训练集和验证集。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from common.data_loader import ROOT, load_data

COLORS = ("#3366ad", "#db642b", "#16826d", "#874fa7")
OUT = ROOT / "results" / "figures"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, V, v, _, _, ids, val_ids, _ = load_data(return_ids=True)
    counts = np.bincount(y)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(range(4), counts, color=COLORS, width=0.65)
    ax.bar_label(bars, padding=4)
    ax.set(xticks=range(4), xlabel="Class", ylabel="Training samples", ylim=(0, max(counts) * 1.14))
    save(fig, "class_counts")

    fig, axes = plt.subplots(2, 2, figsize=(10, 5.5), sharex=True, sharey=True)
    avg, ax = plt.subplots(figsize=(9, 4))
    for c, color in enumerate(COLORS):
        idx = np.flatnonzero(y == c)
        i = idx[0]
        panel = axes.flat[c]
        panel.plot(X[i], color=color)
        panel.set_title(f"Class {c} / train ID {ids[i]}")
        ax.plot(X[idx].mean(axis=0), color=color, label=f"Class {c}")
    fig.supxlabel("Sample index")
    fig.supylabel("Amplitude")
    ax.set(xlabel="Sample index", ylabel="Mean training amplitude")
    ax.legend()
    save(fig, "examples")
    save(avg, "mean_waveforms")

    # 三条路线可直接使用相同的验证集样本 ID。
    idx = np.random.default_rng(42).choice(len(V), size=3000, replace=False)
    np.savetxt(OUT / "pca_ids.csv", val_ids[idx], fmt="%d", header="id", comments="")
    pca = PCA(n_components=2, random_state=42).fit(X)
    points = pca.transform(V[idx])
    fig, ax = plt.subplots(figsize=(7, 5))
    for c, color in enumerate(COLORS):
        z = points[v[idx] == c]
        ax.scatter(z[:, 0], z[:, 1], s=8, alpha=0.5, color=color, label=f"Class {c}")
    ratios = pca.explained_variance_ratio_
    ax.set(xlabel=f"PC1 ({ratios[0]:.1%})", ylabel=f"PC2 ({ratios[1]:.1%})",
           title="Raw waveforms / validation samples")
    ax.legend()
    save(fig, "pca_raw")
    print("Saved figures:", OUT)


if __name__ == "__main__":
    main()

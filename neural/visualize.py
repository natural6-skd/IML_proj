"""保存 CNN 隐藏表示的二维 PCA 图。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


def save_training_curve(history, *, run_id, output_dir):
    """保存训练/验证 loss 与验证 Macro F1 曲线。"""
    rows = list(history)
    if not rows:
        raise ValueError("训练历史不能为空")
    epochs = [row["epoch"] for row in rows]
    train_loss = [row["train_loss"] for row in rows]
    val_loss = [row["val_loss"] for row in rows]
    val_f1 = [row["val_macro_f1"] for row in rows]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / f"{run_id}_training_curve.png"
    fig, (loss_axis, f1_axis) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    loss_axis.plot(epochs, train_loss, label="train loss")
    loss_axis.plot(epochs, val_loss, label="validation loss")
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Cross entropy")
    loss_axis.set_title("Loss")
    loss_axis.legend(frameon=False)
    f1_axis.plot(epochs, val_f1, color="tab:green", label="validation Macro F1")
    f1_axis.set_xlabel("Epoch")
    f1_axis.set_ylabel("Macro F1")
    f1_axis.set_ylim(0, 1)
    f1_axis.set_title("Validation score")
    f1_axis.legend(frameon=False)
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)
    return figure_path


def save_hidden_pca(embeddings, labels, *, run_id, output_dir):
    embeddings = np.asarray(embeddings, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if embeddings.ndim != 2 or embeddings.shape[1] < 2:
        raise ValueError("隐藏表示应为至少二维矩阵")
    if labels.shape != (len(embeddings),):
        raise ValueError("标签数量必须与隐藏表示一致")
    if not np.isfinite(embeddings).all():
        raise ValueError("隐藏表示含非有限值")

    projection = PCA(n_components=2, random_state=42).fit_transform(embeddings)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{run_id}_hidden_pca.csv"
    np.savetxt(
        csv_path, np.column_stack((projection, labels)), delimiter=",",
        header="pc1,pc2,label", comments="",
    )

    figure_path = output_dir / f"{run_id}_hidden_pca.png"
    fig, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
    for label in range(4):
        mask = labels == label
        axis.scatter(projection[mask, 0], projection[mask, 1], s=8, alpha=0.55, label=f"Class {label}")
    axis.set_xlabel("PCA component 1")
    axis.set_ylabel("PCA component 2")
    axis.set_title(f"{run_id}: CNN hidden representation")
    axis.legend(markerscale=2, frameon=False)
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)
    return figure_path

"""运行 C0 MLP 验证集基线，不读取或评估测试集。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common.data_loader import ROOT, load_data
from common.metrics import evaluate, save_results
from .data import make_loaders
from .engine import choose_device, extract_embeddings, fit, seed_everything
from .models import CNN1D, MLP


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="训练心跳信号 MLP 或 1D-CNN 验证集实验")
    parser.add_argument("model", choices=("mlp", "cnn"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto、cpu 或 cuda")
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--weighted", action="store_true", help="按训练集类别频率使用加权交叉熵")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--pca", action="store_true", help="保存验证集隐藏表示的二维 PCA 图和 CSV")
    parser.add_argument("--pca-samples", type=int, default=3000)
    parser.add_argument("--pca-seed", type=int, default=42)
    parser.add_argument("--reason", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.pca_samples <= 0:
        raise ValueError("pca-samples 必须为正数")
    seed_everything(args.seed)
    device = choose_device(args.device)

    # 公共 loader 同时返回测试数组，本脚本只绑定训练和验证部分，不将测试集送入模型。
    X_train, y_train, X_val, y_val, _, _, _, val_ids, _ = load_data(return_ids=True)
    train_loader, val_loader = make_loaders(
        X_train, y_train, X_val, y_val,
        batch_size=args.batch_size, seed=args.seed,
    )
    if args.model == "mlp":
        if args.kernel_size != 5 or args.dropout != 0.0 or args.weighted:
            raise ValueError("MLP 不支持 kernel-size、dropout 或 weighted 参数")
        model = MLP(input_dim=X_train.shape[1], hidden_dims=(128, 64), num_classes=4)
        architecture = [205, 128, 64, 4]
    else:
        model = CNN1D(
            input_length=X_train.shape[1], num_classes=4,
            kernel_size=args.kernel_size, dropout=args.dropout,
        )
        architecture = {
            "conv1": [1, 16, args.kernel_size],
            "pool1": 2,
            "conv2": [16, 32, args.kernel_size],
            "pool2": 2,
            "dense": [64, 4],
            "dropout": args.dropout,
        }
    criterion = None
    class_weights = None
    if args.weighted:
        counts = np.bincount(y_train, minlength=4).astype(np.float64)
        class_weights = (len(y_train) / (4.0 * counts)).astype(np.float32)
        criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights))
    result = fit(
        model, train_loader, val_loader, device=device,
        learning_rate=args.lr, weight_decay=args.weight_decay,
        epochs=args.epochs, patience=args.patience, criterion=criterion,
        metric_fn=evaluate,
    )

    run_id = args.run_id or ("C0_mlp" if args.model == "mlp" else "C1_cnn")
    reason = args.reason or (
        "检验全连接网络能否直接利用205个采样点学习四分类边界，为后续1D-CNN对照建立参照。"
        if args.model == "mlp" else
        "基础1D-CNN对照：利用相邻采样点的局部形状，作为后续卷积核、Dropout和类别加权实验的参照。"
    )

    settings = {
        "model": args.model.upper() if args.model == "mlp" else "1D-CNN",
        "architecture": architecture,
        "optimizer": "Adam",
        "loss": "WeightedCrossEntropyLoss" if args.weighted else "CrossEntropyLoss",
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "best_epoch": result["best_epoch"],
        "seed": args.seed,
        "device": str(device),
        "kernel_size": args.kernel_size if args.model == "cnn" else None,
        "dropout": args.dropout if args.model == "cnn" else None,
        "class_weights": class_weights.tolist() if class_weights is not None else None,
        "reason": reason,
        "data": "shared train and validation split only",
    }
    metrics = save_results(
        run_id, "val", val_ids, y_val, result["y_pred"], settings=settings,
        folder=ROOT / "results",
    )

    history_path = ROOT / "results" / "training_curves" / f"{run_id}_history.csv"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["history"][0]))
        writer.writeheader()
        writer.writerows(result["history"])
    from .visualize import save_training_curve
    curve_path = save_training_curve(
        result["history"], run_id=run_id, output_dir=ROOT / "results" / "figures",
    )

    pca_path = None
    if args.pca:
        from .visualize import save_hidden_pca
        embeddings, embedding_labels = extract_embeddings(model, val_loader, device)
        rng = np.random.default_rng(args.pca_seed)
        sample_size = min(args.pca_samples, len(embeddings))
        sample_indices = np.sort(rng.choice(len(embeddings), size=sample_size, replace=False))
        pca_path = save_hidden_pca(
            embeddings[sample_indices], embedding_labels[sample_indices],
            run_id=run_id, output_dir=ROOT / "results" / "figures",
        )
        np.savetxt(
            ROOT / "results" / "figures" / f"{run_id}_pca_indices.csv",
            sample_indices, fmt="%d", delimiter=",", header="val_position", comments="",
        )

    print(json.dumps({"run_id": run_id, "device": str(device),
                      "best_epoch": result["best_epoch"], "metrics": metrics,
                      "history": str(history_path), "curve": str(curve_path),
                      "pca": str(pca_path) if pca_path else None},
                      ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

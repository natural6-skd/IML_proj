"""运行 C0 MLP 验证集基线，不读取或评估测试集。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from common.data_loader import ROOT, load_data
from common.metrics import evaluate, save_results
from .data import WaveformDataset, make_loaders
from .engine import choose_device, extract_embeddings, fit, predict, seed_everything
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
    parser.add_argument("--test", action="store_true", help="只加载验证阶段保存的最佳权重并评估测试集")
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

    run_id = args.run_id or ("C0_mlp" if args.model == "mlp" else "C1_cnn")
    if args.test:
        _evaluate_test(run_id, device=device, batch_size=args.batch_size)
        return

    X_train, y_train, X_val, y_val, _, _, _, val_ids, _ = load_data(return_ids=True)
    train_loader, val_loader = make_loaders(
        X_train, y_train, X_val, y_val,
        batch_size=args.batch_size, seed=args.seed,
    )
    model, architecture = _build_model(
        args.model, input_length=X_train.shape[1],
        kernel_size=args.kernel_size, dropout=args.dropout,
    )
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
        "checkpoint": f"models/{run_id}_best.pt",
        "reason": reason,
        "data": "shared train and validation split only",
    }
    metrics = save_results(
        run_id, "val", val_ids, y_val, result["y_pred"], settings=settings,
        folder=ROOT / "results",
    )

    checkpoint_path = ROOT / "results" / "models" / f"{run_id}_best.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, checkpoint_path)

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
                      "checkpoint": str(checkpoint_path),
                      "pca": str(pca_path) if pca_path else None},
                      ensure_ascii=False, indent=2))


def _build_model(model_name, *, input_length, kernel_size, dropout):
    if model_name == "mlp":
        model = MLP(input_dim=input_length, hidden_dims=(128, 64), num_classes=4)
        return model, [input_length, 128, 64, 4]
    model = CNN1D(
        input_length=input_length, num_classes=4,
        kernel_size=kernel_size, dropout=dropout,
    )
    architecture = {
        "conv1": [1, 16, kernel_size],
        "pool1": 2,
        "conv2": [16, 32, kernel_size],
        "pool2": 2,
        "dense": [64, 4],
        "dropout": dropout,
    }
    return model, architecture


def _evaluate_test(run_id, *, device, batch_size):
    result_path = ROOT / "results" / f"{run_id}_val.json"
    checkpoint_path = ROOT / "results" / "models" / f"{run_id}_best.pt"
    if not result_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"找不到 {run_id} 验证记录或最佳权重。先用完全相同的参数运行验证阶段。"
        )
    validation = json.loads(result_path.read_text(encoding="utf-8"))
    settings = validation["settings"]
    if validation.get("split") != "val" or settings.get("data") != "shared train and validation split only":
        raise ValueError("指定 run_id 没有对应的验证集选模记录")
    model_type = settings.get("model")
    if model_type == "MLP":
        model, _ = _build_model("mlp", input_length=205, kernel_size=5, dropout=0.0)
    elif model_type == "1D-CNN":
        model, _ = _build_model(
            "cnn", input_length=205,
            kernel_size=int(settings["kernel_size"]),
            dropout=float(settings.get("dropout") or 0.0),
        )
    else:
        raise ValueError(f"不支持的检查点模型类型：{model_type}")

    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    data = load_data(return_ids=True)
    X_test, y_test, test_ids = data[4], data[5], data[8]
    test_loader = DataLoader(
        WaveformDataset(X_test, y_test), batch_size=batch_size, shuffle=False,
    )
    y_true, y_pred = predict(model, test_loader, device)
    test_settings = {
        **settings,
        "selected_by": "validation Macro F1",
        "validation_run_id": run_id,
        "validation_macro_f1": validation["macro_f1"],
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "data": "shared test split evaluated once after validation selection",
    }
    metrics = save_results(
        run_id, "test", test_ids, y_true, y_pred,
        settings=test_settings, folder=ROOT / "results",
    )
    print(json.dumps({
        "run_id": run_id,
        "split": "test",
        "selected_by": "validation Macro F1",
        "validation_macro_f1": validation["macro_f1"],
        "metrics": metrics,
        "result": str(ROOT / "results" / f"{run_id}_test.json"),
        "predictions": str(ROOT / "results" / "predictions" / f"{run_id}_test.csv"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

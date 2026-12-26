"""运行 C0 MLP 验证集基线，不读取或评估测试集。"""

import argparse
import csv
import json
from pathlib import Path

import torch

from common.data_loader import ROOT, load_data
from common.metrics import evaluate, save_results
from .data import make_loaders
from .engine import choose_device, fit, seed_everything
from .models import MLP


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="训练心跳信号 MLP 验证集基线")
    parser.add_argument("model", choices=("mlp",), help="当前周五交付为 mlp")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto、cpu 或 cuda")
    parser.add_argument("--run-id", default="C0_mlp")
    parser.add_argument(
        "--reason",
        default="周五基线：检验全连接网络能否直接利用205个采样点学习四分类边界，为后续1D-CNN对照建立参照。",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed)
    device = choose_device(args.device)

    # 公共 loader 同时返回测试数组，本脚本只绑定训练和验证部分，不将测试集送入模型。
    X_train, y_train, X_val, y_val, _, _, _, val_ids, _ = load_data(return_ids=True)
    train_loader, val_loader = make_loaders(
        X_train, y_train, X_val, y_val,
        batch_size=args.batch_size, seed=args.seed,
    )
    model = MLP(input_dim=X_train.shape[1], hidden_dims=(128, 64), num_classes=4)
    result = fit(
        model, train_loader, val_loader, device=device,
        learning_rate=args.lr, weight_decay=args.weight_decay,
        epochs=args.epochs, patience=args.patience, metric_fn=evaluate,
    )

    settings = {
        "model": "MLP",
        "architecture": [205, 128, 64, 4],
        "optimizer": "Adam",
        "loss": "CrossEntropyLoss",
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "best_epoch": result["best_epoch"],
        "seed": args.seed,
        "device": str(device),
        "reason": args.reason,
        "data": "shared train and validation split only",
    }
    metrics = save_results(
        args.run_id, "val", val_ids, y_val, result["y_pred"], settings=settings,
        folder=ROOT / "results",
    )

    history_path = ROOT / "results" / "training_curves" / f"{args.run_id}_history.csv"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["history"][0]))
        writer.writeheader()
        writer.writerows(result["history"])

    print(json.dumps({"run_id": args.run_id, "device": str(device),
                      "best_epoch": result["best_epoch"], "metrics": metrics,
                      "history": str(history_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

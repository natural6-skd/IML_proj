"""四分类统一指标和逐样本预测保存。"""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from .data_loader import ROOT

LABELS = [0, 1, 2, 3]


def evaluate(y_true, y_pred):
    true, pred = np.asarray(y_true), np.asarray(y_pred)
    if true.ndim != 1 or true.shape != pred.shape or not true.size:
        raise ValueError("真实标签和预测类别应为等长、非空的一维数组")
    if not (np.isin(true, LABELS).all() and np.isin(pred, LABELS).all()):
        raise ValueError("标签应为 0、1、2、3，请先将概率转换为类别编号")
    recall = recall_score(true, pred, labels=LABELS, average=None, zero_division=0)
    precision = precision_score(true, pred, labels=LABELS, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, labels=LABELS, average="macro", zero_division=0)),
        **{f"recall_{i}": float(recall[i]) for i in LABELS},
        **{f"precision_{i}": float(precision[i]) for i in LABELS},
        "confusion_matrix": confusion_matrix(true, pred, labels=LABELS).tolist(),
    }


def save_results(run_id, split, ids, y_true, y_pred, *, settings=None, folder=ROOT / "results"):
    """保存指标和预测，重复使用同一编号会更新对应结果。"""
    if split not in ("val", "test") or not run_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("请用字母、数字、下划线或短横线命名实验，split 使用 val 或 test")
    metrics = evaluate(y_true, y_pred)
    ids = np.asarray(ids)
    if ids.shape != np.shape(y_true) or np.unique(ids).size != ids.size:
        raise ValueError("ID 必须与标签一一对应")
    path = Path(folder)
    (path / "predictions").mkdir(parents=True, exist_ok=True)
    name = f"{run_id}_{split}"
    with (path / "predictions" / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "y_true", "y_pred"])
        writer.writerows(zip(ids, y_true, y_pred))
    record = {"run_id": run_id, "split": split, "settings": settings or {}, **metrics}
    (path / f"{name}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics

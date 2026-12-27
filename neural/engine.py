"""MLP/CNN 可共用的训练、验证、早停和预测流程。"""

import copy
import random

import numpy as np
import torch
from torch import nn


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested="auto"):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求使用 CUDA，但当前环境未检测到可用 GPU")
    return device


def _default_evaluate(y_true, y_pred):
    # 延迟导入公共指标模块，方便独立测试网络和训练循环。
    from common.metrics import evaluate
    return evaluate(y_true, y_pred)


def predict(model, loader, device):
    model.eval()
    predictions = []
    truths = []
    with torch.no_grad():
        for waveforms, labels in loader:
            logits = model(waveforms.to(device))
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            truths.append(labels.numpy())
    return np.concatenate(truths), np.concatenate(predictions)


def extract_embeddings(model, loader, device):
    """按 loader 顺序导出模型的最后隐藏层表示和对应标签。"""
    model.eval()
    embeddings = []
    truths = []
    with torch.no_grad():
        for waveforms, labels in loader:
            embeddings.append(model.encode(waveforms.to(device)).cpu().numpy())
            truths.append(labels.numpy())
    return np.concatenate(embeddings), np.concatenate(truths)


def fit(model, train_loader, val_loader, *, device="cpu", learning_rate=1e-3,
        weight_decay=0.0, epochs=20, patience=5, min_delta=0.0,
        criterion=None, metric_fn=None):
    """按验证集 Macro F1 早停并恢复最佳权重，返回历史与最佳验证预测。"""
    if epochs <= 0 or patience <= 0 or learning_rate <= 0 or weight_decay < 0 or min_delta < 0:
        raise ValueError("训练轮数、patience 和学习率须为正数，其余参数不能为负数")

    device = torch.device(device)
    model.to(device)
    criterion = criterion or nn.CrossEntropyLoss()
    criterion.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    metric_fn = metric_fn or _default_evaluate

    history = []
    best_f1 = -float("inf")
    best_val_loss = float("inf")
    best_state = None
    best_metrics = None
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for waveforms, labels in train_loader:
            waveforms = waveforms.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(waveforms)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * len(labels)
            train_count += len(labels)

        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        val_truth = []
        val_pred = []
        with torch.no_grad():
            for waveforms, labels in val_loader:
                waveforms = waveforms.to(device)
                labels_on_device = labels.to(device)
                logits = model(waveforms)
                loss = criterion(logits, labels_on_device)
                val_loss_sum += loss.item() * len(labels)
                val_count += len(labels)
                val_truth.append(labels.numpy())
                val_pred.append(logits.argmax(dim=1).cpu().numpy())

        if not train_count or not val_count:
            raise ValueError("训练集和验证集都必须至少包含一个 batch")
        y_true = np.concatenate(val_truth)
        y_pred = np.concatenate(val_pred)
        metrics = metric_fn(y_true, y_pred)
        train_loss = train_loss_sum / train_count
        val_loss = val_loss_sum / val_count
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": float(metrics["macro_f1"]),
        }
        for label in range(4):
            row[f"val_recall_{label}"] = float(metrics.get(f"recall_{label}", 0.0))
        history.append(row)

        score = float(metrics["macro_f1"])
        improved = (score > best_f1 + min_delta or
                    (abs(score - best_f1) <= min_delta and val_loss < best_val_loss))
        if improved:
            best_f1 = score
            best_val_loss = val_loss
            best_state = copy.deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})
            best_metrics = metrics
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    model.to(device)
    y_true, y_pred = predict(model, val_loader, device)
    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "y_true": y_true,
        "y_pred": y_pred,
    }

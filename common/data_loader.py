"""从原始 CSV 或课程压缩包读取心跳波形。保留原始采样值和行顺序。"""
import csv
import hashlib
import io
import os
import warnings
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "processed.npz"
SPLIT = DATA / "splits.npz"
N, LENGTH = 100_000, 205


def source_path():
    """可用 HEARTBEAT_SOURCE 指定其他位置的 CSV 或 ZIP。"""
    if os.getenv("HEARTBEAT_SOURCE"):
        return Path(os.environ["HEARTBEAT_SOURCE"]).resolve(strict=True)
    for path in (DATA / "train.csv", ROOT / "11-heartbeat.zip",
                 DATA / "11-heartbeat.zip", ROOT.parent / "11-heartbeat.zip",
                 ROOT / "11-heartbeat" / "train.csv", ROOT / "train.csv"):
        if path.is_file():
            return path
    raise FileNotFoundError("请把 11-heartbeat.zip 放到项目根目录，或提供 data/train.csv")


def parse_signals(signals, ids=None):
    """严格检查每行，避免遇到坏数据时只解析一部分。"""
    X = np.empty((len(signals), LENGTH), dtype=np.float32)
    for i, signal in enumerate(signals):
        try:
            fields = signal.split(",")
            if len(fields) != LENGTH:
                raise ValueError(f"预期 {LENGTH} 个值，实际 {len(fields)} 个")
            X[i] = np.asarray(fields, dtype=np.float32)
            if not np.isfinite(X[i]).all():
                raise ValueError("含 NaN 或无穷大")
        except (ValueError, AttributeError, OverflowError) as exc:
            sample = ids[i] if ids is not None else i
            raise ValueError(f"波形错误，样本 {sample}，{exc}") from exc
    return X


def validate_data(X, y, ids):
    if X.shape != (N, LENGTH) or y.shape != (N,) or ids.shape != (N,):
        raise ValueError(f"样本维度不正确：{X.shape}, {y.shape}, {ids.shape}")
    if X.dtype != np.float32 or y.dtype != np.int64 or ids.dtype != np.int64:
        raise ValueError("预期 float32 波形、int64 标签和 ID")
    if not np.isfinite(X).all() or set(np.unique(y)) != {0, 1, 2, 3}:
        raise ValueError("波形存在无效值或标签不符合四分类要求")
    if len(np.unique(ids)) != N:
        raise ValueError("发现重复 ID")


def _read_csv(stream):
    # 按批解析，避免把 10 万条很长的字符串同时留在内存里。
    import itertools
    reader = csv.DictReader(stream)
    if reader.fieldnames != ["id", "heartbeat_signals", "label"]:
        raise ValueError(f"请检查 train.csv 的表头：{reader.fieldnames}")
    X = np.empty((N, LENGTH), dtype=np.float32)
    y = np.empty(N, dtype=np.int64)
    ids = np.empty(N, dtype=np.int64)
    start = 0
    while batch := list(itertools.islice(reader, 2000)):
        end = start + len(batch)
        if end > N:
            raise ValueError("样本过多，请检查原始文件")
        for i, row in enumerate(batch, start):
            if None in row or None in row.values():
                raise ValueError(f"CSV 第 {i + 2} 行列数异常")
            ids[i] = int(row["id"])
            label = float(row["label"])
            if label not in (0, 1, 2, 3):
                raise ValueError(f"样本 {ids[i]} 的标签异常")
            y[i] = int(label)
        X[start:end] = parse_signals([r["heartbeat_signals"] for r in batch], ids[start:end])
        start = end
    if start != N:
        raise ValueError(f"实际读到 {start} 条，预期 {N} 条")
    return X, y, ids


def fingerprint(*arrays):
    """按顺序计算指纹，让共享索引能检测不同的数据或行顺序。"""
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.hexdigest()


def load_raw_data(use_cache=True):
    """返回 X、y、ids。源文件路径、大小或修改时间发生变化时刷新缓存。"""
    src = source_path()
    stat = src.stat()
    key = f"v1|{src}|{stat.st_size}|{stat.st_mtime_ns}"
    if use_cache and CACHE.exists():
        try:
            with np.load(CACHE, allow_pickle=False) as cache:
                if cache["key"].item() == key:
                    arrays = cache["X"], cache["y"], cache["ids"]
                    validate_data(*arrays)
                    return arrays
        except (KeyError, ValueError, OSError, zipfile.BadZipFile, EOFError):
            warnings.warn("缓存不可用，正在重新解析原始数据")
    if src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as archive:
            names = [n for n in archive.namelist() if Path(n).name == "train.csv"]
            if len(names) != 1:
                raise ValueError("压缩包中需要恰好一份 train.csv")
            with archive.open(names[0]) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as f:
                arrays = _read_csv(f)
    else:
        with src.open(encoding="utf-8-sig", newline="") as f:
            arrays = _read_csv(f)
    validate_data(*arrays)
    if use_cache:
        DATA.mkdir(exist_ok=True)
        X, y, ids = arrays
        np.savez(CACHE, X=X, y=y, ids=ids, key=key)
    return arrays


def load_data(return_ids=False):
    """默认返回 X_train, y_train, X_val, y_val, X_test, y_test。
    若 return_ids=True，末尾追加 train_ids, val_ids, test_ids。
    """
    from .split import get_indices
    X, y, ids = load_raw_data()
    indices = get_indices(y, fingerprint(X, y, ids))
    result = tuple(arr[idx] for idx in indices for arr in (X, y))
    if return_ids:
        return result + tuple(ids[idx] for idx in indices)
    return result

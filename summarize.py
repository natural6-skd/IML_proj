"""把 A/B/C 的指标 JSON 汇总为 CSV，按实际类别统计误判。"""
import argparse
import csv
import json
from common.data_loader import ROOT

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--split", choices=["val", "test"], default="val")
split = parser.parse_args().split
folder = ROOT / "results"
records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob(f"*_{split}.json"))]
if not records:
    raise SystemExit("未找到对应结果。请先用 save_results 保存指标。")
keys = ["run_id", "split", "macro_f1", "accuracy", "recall_0", "recall_1", "recall_2",
        "recall_3", "precision_1", "most_common_error", "error_count"]
with (folder / f"summary_{split}.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
    writer.writeheader()
    for row in records:
        matrix = row["confusion_matrix"]
        count, i, j = max((matrix[i][j], i, j) for i in range(4) for j in range(4) if i != j)
        pair = f"{i} -> {j}" if count else "none"
        writer.writerow(dict(row, most_common_error=pair, error_count=count))
        print(row["run_id"], round(row["macro_f1"], 5), pair, count)

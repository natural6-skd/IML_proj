"""在项目根目录运行 python -m traditional.train --help。默认只评估验证集。"""
import argparse
from time import perf_counter
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common.data_loader import load_data
from common.metrics import evaluate, save_results
from common.split import SEED


def build_model(args):
    if args.model == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if args.model == "lr":
        # 标准化参数只在训练集上拟合。
        return make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=1000))
    return RandomForestClassifier(n_estimators=args.trees, max_depth=args.depth,
                                  class_weight=args.weight, random_state=SEED, n_jobs=args.jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["dummy", "lr", "rf"])
    parser.add_argument("--C", type=float, default=1.0, help="逻辑回归正则化系数的倒数")
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--depth", type=int, default=None, help="默认不限树深")
    parser.add_argument("--weight", choices=["balanced", "balanced_subsample"])
    parser.add_argument("--jobs", type=int, default=2, help="随机森林并行线程数")
    parser.add_argument("--test", action="store_true", help="仅在最终方案锁定后使用")
    args = parser.parse_args()
    names = {"dummy": "A0_dummy", "lr": f"A1_lr_C{args.C:g}".replace(".", "p"),
             "rf": f"A2_rf_{args.trees}_depth{args.depth}_{args.weight or 'plain'}"}
    name = names[args.model]
    X, y, Xv, yv, Xt, yt, _, iv, it = load_data(return_ids=True)
    split, X_eval, y_eval, ids = ("test", Xt, yt, it) if args.test else ("val", Xv, yv, iv)
    model = build_model(args)
    start = perf_counter()
    model.fit(X, y)
    elapsed = perf_counter() - start
    train_f1 = evaluate(y, model.predict(X))["macro_f1"]
    settings = dict(vars(args), seed=SEED, train_macro_f1=train_f1, fit_seconds=elapsed)
    scores = save_results(name, split, ids, y_eval, model.predict(X_eval), settings=settings)
    print(name, split, f"fit={elapsed:.1f}s  train F1={train_f1:.4f}")
    for key, value in scores.items():
        print(key, value if isinstance(value, list) else round(value, 5))


if __name__ == "__main__":
    main()

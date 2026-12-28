"""Run B2-B5 on validation by default. Use --test only for a frozen model."""
import argparse
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from common.data_loader import load_data
from common.metrics import evaluate, save_results
from common.split import SEED
from .morphology import groups

HAND = ("stats", "peaks", "slopes", "energy")
RUNS = {
    "B2_shape": (HAND, None, "Add timing and local shape lost in B1."),
    "B3_combined": (HAND + ("raw",), None, "Check whether raw samples complement B2."),
    **{f"B4_no_{g}": (tuple(k for k in HAND if k != g), None,
                     f"Remove {g} alone from B2 to assess its incremental value.")
       for g in HAND[1:]},
    "B5_weighted": (HAND, "balanced", "Test inverse-frequency weighting for class 1 against B2."),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", choices=RUNS)
    parser.add_argument("--test", action="store_true", help="Evaluate one explicitly selected model on test.")
    args = parser.parse_args(argv)
    if args.test and len(args.runs or []) != 1:
        parser.error("--test requires exactly one frozen model via --runs")
    X, y, V, v, T, t, _, val_ids, test_ids = load_data(return_ids=True)
    split, signals, labels, ids = ("test", T, t, test_ids) if args.test else ("val", V, v, val_ids)
    train, holdout = groups(X), groups(signals)
    for run in args.runs or RUNS:
        keys, weight, reason = RUNS[run]
        names = [name for k in keys for name in train[k][0]]
        A, B = [np.column_stack([data[k][1] for k in keys]) for data in (train, holdout)]
        if not np.isfinite(A).all() or not np.isfinite(B).all():
            raise ValueError("Non-finite input")
        model = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=4,
                                       max_depth=None, class_weight=weight)
        model.fit(A, y)
        settings = dict(seed=SEED, rf=model.get_params(), features=names, reason=reason,
                        train_macro_f1=evaluate(y, model.predict(A))["macro_f1"],
                        importance=dict(zip(names, model.feature_importances_.tolist())))
        scores = save_results(run, split, ids, labels, model.predict(B), settings=settings)
        print(run, split, len(names), scores, flush=True)


if __name__ == "__main__":
    main()

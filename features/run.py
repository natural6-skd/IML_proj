"""Run B2-B5 on the shared validation split with python -m features.run."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
    args = parser.parse_args()
    X, y, V, v, _, _, _, ids, _ = load_data(return_ids=True)
    train, val = groups(X), groups(V)
    for run in args.runs:
        keys, weight, reason = RUNS[run]
        names = [name for k in keys for name in train[k][0]]
        A, B = [np.column_stack([data[k][1] for k in keys]) for data in (train, val)]
        if not np.isfinite(A).all() or not np.isfinite(B).all():
            raise ValueError("Non-finite input")
        model = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=4,
                                       max_depth=None, class_weight=weight)
        model.fit(A, y)
        settings = dict(seed=SEED, rf=model.get_params(), features=names, reason=reason,
                        train_macro_f1=evaluate(y, model.predict(A))["macro_f1"],
                        importance=dict(zip(names, model.feature_importances_.tolist())))
        scores = save_results(run, "val", ids, v, model.predict(B), settings=settings)
        print(run, len(names), scores, flush=True)


if __name__ == "__main__":
    main()

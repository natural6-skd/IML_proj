"""Planned padding controls only. Never select or evaluate a test model here."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from common.data_loader import load_data
from common.metrics import evaluate, save_results
from common.split import SEED


def trailing(X):
    """Count exact suffix zeros, retaining interior zeros."""
    return np.where(X.any(axis=1), np.argmax(X[:, ::-1] != 0, axis=1), X.shape[1])


def stretch(X):
    """Map the retained prefix to the full grid, including both endpoints."""
    out = np.zeros_like(X, dtype=np.float32)
    for i, n in enumerate(X.shape[1] - trailing(X)):
        if n:
            out[i] = np.interp(np.linspace(0, n - 1, X.shape[1]), np.arange(n), X[i, :n])
    return out


def main():
    X, y, V, v, _, _, _, ids, _ = load_data(return_ids=True)

    def measure(run, model, train, val, reason):
        model.fit(train, y)
        settings = dict(seed=SEED, model=type(model).__name__, params=model.get_params(),
                        reason=reason, train_macro_f1=evaluate(y, model.predict(train))["macro_f1"])
        scores = save_results(run, "val", ids, v, model.predict(val), settings=settings)
        print(run, scores, flush=True)

    measure("B6_zeros", DecisionTreeClassifier(max_depth=3, random_state=SEED),
            trailing(X)[:, None], trailing(V)[:, None],
            "Measure the predictive value of trailing zero count alone.")
    for run, transform, reason in [
        ("B7_raw", lambda x: x, "Reproduce A2 locally as paired raw control."),
        ("B7_stretch", stretch, "Remove trailing zeros and linearly stretch to 205 points."),
    ]:
        measure(run, RandomForestClassifier(n_estimators=100, n_jobs=4, random_state=SEED),
                transform(X), transform(V), reason)


if __name__ == "__main__":
    main()

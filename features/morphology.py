"""Feature groups for B2 and its ablations. All positions are sample indices."""
import numpy as np
from scipy.signal import find_peaks
from .stats import NAMES, extract_stats


def peak_features(row):
    # Zero boundaries allow a peak at index 0 or 204. Width is at half prominence.
    peaks, prop = find_peaks(np.pad(row, 1), prominence=.15, distance=8, width=(None, None))
    peaks -= 1
    if not len(peaks):
        return (0, -1, 0, 0, -1, 0, 0)
    order = np.argsort(-prop["prominences"], kind="stable")
    first = order[0]
    lead = (len(peaks), peaks[first], prop["widths"][first], prop["prominences"][first])
    if len(order) == 1:
        return lead + (-1, 0, 0)
    second = order[1]
    return lead + (abs(peaks[first] - peaks[second]), prop["widths"][second],
                   prop["prominences"][second])


def groups(X):
    stats = extract_stats(X)
    peaks = np.asarray([peak_features(row) for row in X])
    d = np.diff(X, axis=1)
    slopes = np.column_stack((d.max(1), d.min(1), d.argmax(1), d.argmin(1),
                              np.abs(d).sum(1), (d ** 2).sum(1)))
    # Short opening segment separates the initial spike from the following trough.
    blocks = np.split(X, [8, 24, 48, 72, 96, 120, 144, 168], axis=1)
    energy = np.column_stack([(block ** 2).mean(1) for block in blocks])
    return {
        "stats": (NAMES, stats),
        "peaks": (("peak_count", "peak_index", "peak_width", "prominence",
                   "peak_gap", "second_width", "second_prominence"), peaks),
        "slopes": (("max_rise", "max_fall", "rise_index", "fall_index",
                    "total_variation", "diff_energy"), slopes),
        "energy": (tuple(f"power_{i}" for i in range(len(blocks))), energy),
        "raw": (tuple(f"x_{i}" for i in range(X.shape[1])), X),
    }

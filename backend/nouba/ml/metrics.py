"""Evaluation of probabilistic predictions: discrimination, calibration, equity, drift."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def calibration_bins(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    """Equal-count bins: mean predicted risk vs observed rate, with a 95 % interval."""
    order = np.argsort(p, kind="stable")
    out = []
    for chunk in np.array_split(order, bins):
        if len(chunk) == 0:
            continue
        n = int(len(chunk))
        k = int(y[chunk].sum())
        lo, hi = wilson(k, n)
        out.append({
            "mean_predicted": float(p[chunk].mean()),
            "observed": k / n,
            "low": lo,
            "high": hi,
            "n": n,
        })
    return out


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    total = len(y)
    return float(sum(b["n"] / total * abs(b["mean_predicted"] - b["observed"]) for b in calibration_bins(y, p, bins)))


def summary(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    base = float(y.mean())
    brier = float(brier_score_loss(y, p))
    ref = base * (1 - base)
    return {
        "n": int(len(y)),
        "base_rate": base,
        "mean_predicted": float(p.mean()),
        "auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": brier,
        "brier_skill": float(1 - brier / ref) if ref > 0 else 0.0,
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece": expected_calibration_error(y, p),
    }


def group_report(y: np.ndarray, p: np.ndarray, groups: dict[str, Sequence[str]], min_n: int = 200) -> list[dict]:
    """Calibration and discrimination per group (sex, age band, coverage, area).

    The model never sees these attributes; the audit checks that its errors are
    not concentrated on one group.
    """
    rows = []
    for attribute, values in groups.items():
        arr = np.asarray(values)
        for g in sorted(set(arr.tolist())):
            mask = arr == g
            n = int(mask.sum())
            if n == 0:
                continue
            yy, pp = y[mask], p[mask]
            obs = float(yy.mean())
            row = {
                "attribute": attribute,
                "group": g,
                "n": n,
                "observed": obs,
                "mean_predicted": float(pp.mean()),
                "gap": float(pp.mean() - obs),
                "auc": float(roc_auc_score(yy, pp)) if 0 < yy.sum() < n else None,
                "reliable": n >= min_n,
            }
            rows.append(row)
    return rows


def psi(reference: np.ndarray, current: np.ndarray, *, categorical: bool = False, bins: int = 10) -> float:
    """Population stability index; above 0.2 is usually read as a material shift."""
    if len(reference) == 0 or len(current) == 0:
        return 0.0
    if categorical:
        cats = sorted(set(np.asarray(reference).tolist()) | set(np.asarray(current).tolist()), key=str)
        ref = np.array([(np.asarray(reference) == c).mean() for c in cats])
        cur = np.array([(np.asarray(current) == c).mean() for c in cats])
    else:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            return 0.0
        edges[0], edges[-1] = -np.inf, np.inf
        ref = np.histogram(reference, edges)[0] / len(reference)
        cur = np.histogram(current, edges)[0] / len(current)
    ref = np.clip(ref, 1e-4, None)
    cur = np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))

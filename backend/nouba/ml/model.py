"""Training, calibration, explanation and storage of the no-show models."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from nouba.ml import features as F

ALGORITHMS = ("logistic", "gradient_boosting")


def _logistic() -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), F.NUMERIC),
        ("bin", "passthrough", F.BINARY),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), F.CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.5, max_iter=3000))])


def _boosting() -> Pipeline:
    pre = ColumnTransformer([
        ("num", "passthrough", F.NUMERIC + F.BINARY),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), F.CATEGORICAL),
    ])
    n_num = len(F.NUMERIC) + len(F.BINARY)
    cat_mask = [False] * n_num + [True] * len(F.CATEGORICAL)
    clf = HistGradientBoostingClassifier(
        max_iter=220, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=80,
        l2_regularization=1.0, categorical_features=cat_mask, random_state=7,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


@dataclass
class NoShowModel:
    """A fitted pipeline plus an optional isotonic calibration and a background sample."""

    algorithm: str
    pipeline: Pipeline
    calibrator: IsotonicRegression | None
    background: pd.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.pipeline.predict_proba(X[F.COLUMNS])[:, 1]
        if self.calibrator is not None:
            raw = self.calibrator.predict(raw)
        return np.clip(raw, 0.005, 0.995)

    def explain(self, X: pd.DataFrame, max_background: int = 32) -> list[dict[str, float]]:
        """Contribution of each group of features, in log-odds.

        For one appointment, the effect of a group is the change in predicted log-odds
        when that group alone is replaced by values from typical appointments (the
        background sample). For the logistic model this equals the exact additive
        contribution; for boosting it is a faithful local approximation.
        """
        if len(X) == 0:
            return []
        bg = self.background.iloc[:max_background].reset_index(drop=True)
        base = _logit(self.predict(X))
        n, b = len(X), len(bg)
        out: list[dict[str, float]] = [dict() for _ in range(n)]
        Xr = X[F.COLUMNS].reset_index(drop=True)
        rep = Xr.loc[np.repeat(np.arange(n), b)].reset_index(drop=True)
        tiled = bg.loc[np.tile(np.arange(b), n)].reset_index(drop=True)
        for group, cols in F.GROUPS.items():
            swapped = rep.copy()
            swapped[cols] = tiled[cols].to_numpy()
            alt = _logit(self.predict(swapped)).reshape(n, b).mean(axis=1)
            for i in range(n):
                out[i][group] = float(base[i] - alt[i])
        return out


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit(algorithm: str, X_train: pd.DataFrame, y_train: np.ndarray,
        X_cal: pd.DataFrame, y_cal: np.ndarray, seed: int = 7) -> NoShowModel:
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algorithm}")
    pipe = _logistic() if algorithm == "logistic" else _boosting()
    pipe.fit(X_train[F.COLUMNS], y_train)
    calibrator = None
    if algorithm == "gradient_boosting":
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(pipe.predict_proba(X_cal[F.COLUMNS])[:, 1], y_cal)
    background = X_train[F.COLUMNS].sample(n=min(64, len(X_train)), random_state=seed).reset_index(drop=True)
    return NoShowModel(algorithm, pipe, calibrator, background)


def save(model: NoShowModel, directory: Path, name: str) -> tuple[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.joblib"
    joblib.dump(model, path, compress=3)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return str(path), digest


class ArtifactIntegrityError(RuntimeError):
    pass


def load(path: str, sha256: str) -> NoShowModel:
    """Load an artifact written by this application, after checking its SHA-256.

    joblib uses pickle, which can run code: the checksum stored in the database
    makes sure the file is the one the application itself wrote.
    """
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ArtifactIntegrityError(f"checksum mismatch for {path}")
    model = joblib.load(path)
    if not isinstance(model, NoShowModel):
        raise ArtifactIntegrityError("unexpected artifact type")
    return model

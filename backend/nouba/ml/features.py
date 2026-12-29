"""Features known before an appointment, computed without looking into the future.

Training rows and scoring rows go through the same function, so the model sees
exactly the same definitions in both cases.
"""

from __future__ import annotations

from datetime import date
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nouba.ml.simulate import is_ramadan, is_winter

TZ = ZoneInfo("Africa/Casablanca")

NUMERIC = ["log_lead", "hist_rate", "log_prior_n"]
BINARY = ["first_visit", "pm", "winter", "ramadan", "far_in_winter"]
CATEGORICAL = ["dist_band", "weekday", "specialty", "confirmation"]
COLUMNS = NUMERIC + BINARY + CATEGORICAL

# Columns grouped into the reasons a receptionist can understand.
GROUPS: dict[str, list[str]] = {
    "lead": ["log_lead"],
    "history": ["hist_rate", "log_prior_n"],
    "first_visit": ["first_visit"],
    "distance": ["dist_band"],
    "season": ["winter", "ramadan", "far_in_winter"],
    "moment": ["weekday", "pm"],
    "specialty": ["specialty"],
    "confirmation": ["confirmation"],
}

PRIOR = 0.22   # smoothing towards a typical no-show rate
PRIOR_WEIGHT = 2.0

BASE_SQL = """
SELECT a.id AS appointment_id, a.patient_id, a.kind, a.status, a.confirmation, a.booked_at,
       s.starts_at, sp.code AS specialty, p.distance_km::float8 AS distance_km,
       p.sex, p.birth_year, p.insurance, p.milieu
  FROM appointment a
  JOIN clinic_session s ON s.id = a.session_id
  JOIN specialty sp ON sp.id = s.specialty_id
  JOIN patient p ON p.id = a.patient_id
"""


def band(km: np.ndarray) -> np.ndarray:
    return np.select([km < 5, km < 20, km < 50], [0, 1, 2], 3)


def history_counts(resolved: pd.DataFrame) -> pd.DataFrame:
    """For each resolved appointment: visits and no-shows of the patient strictly before it."""
    r = resolved.sort_values(["patient_id", "starts_at", "appointment_id"]).copy()
    r["ns"] = (r["status"] == "no_show").astype(int)
    g = r.groupby("patient_id", sort=False)
    r["prior_n"] = g.cumcount()
    r["prior_ns"] = g["ns"].cumsum() - r["ns"]
    return r[["appointment_id", "prior_n", "prior_ns"]]


def history_totals(resolved: pd.DataFrame, before: pd.Timestamp) -> pd.DataFrame:
    past = resolved[resolved["starts_at"] < before]
    agg = past.assign(ns=(past["status"] == "no_show").astype(int)).groupby("patient_id").agg(
        prior_n=("ns", "size"), prior_ns=("ns", "sum"))
    return agg.reset_index()


def assemble(rows: pd.DataFrame) -> pd.DataFrame:
    """rows needs: starts_at, booked_at, kind, confirmation, specialty, distance_km, prior_n, prior_ns."""
    local = rows["starts_at"].dt.tz_convert(TZ)
    days = local.dt.date
    lead = (rows["starts_at"] - rows["booked_at"]).dt.total_seconds().clip(lower=0) / 86400.0
    prior_n = rows["prior_n"].fillna(0).astype(float)
    prior_ns = rows["prior_ns"].fillna(0).astype(float)
    dist = band(rows["distance_km"].to_numpy())
    winter = np.array([is_winter(d) for d in days], dtype=int)
    conf = rows["confirmation"].replace({"declined": "sms_sent"})
    out = pd.DataFrame({
        "log_lead": np.log1p(lead / 7.0),
        "hist_rate": (prior_ns + PRIOR * PRIOR_WEIGHT) / (prior_n + PRIOR_WEIGHT),
        "log_prior_n": np.log1p(prior_n),
        "first_visit": (rows["kind"] == "first").astype(int).to_numpy(),
        "pm": (local.dt.hour >= 12).astype(int).to_numpy(),
        "winter": winter,
        "ramadan": np.array([is_ramadan(d) for d in days], dtype=int),
        "far_in_winter": ((dist >= 2) & (winter == 1)).astype(int),
        "dist_band": dist.astype(str),
        "weekday": local.dt.weekday.astype(str).to_numpy(),
        "specialty": rows["specialty"].to_numpy(),
        "confirmation": conf.to_numpy(),
    }, index=rows.index)
    return out[COLUMNS]


def age_band_from(birth_year: pd.Series, on: pd.Series) -> np.ndarray:
    age = on.dt.year - birth_year
    return np.select([age < 18, age < 35, age < 60], ["0-17", "18-34", "35-59"], "60+")


def lead_days(log_lead: float) -> int:
    return int(round(7 * np.expm1(log_lead)))


def day_index(d: date) -> int:
    return d.toordinal()

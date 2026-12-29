"""Who should the reception desk call today?

A reminder call lowers the chance that a high-risk patient misses the visit
(Oikonomidi et al., 2023: median risk ratio 0.61 for model-targeted phone calls).
Some of the patients reached say they cannot come: their slot is released early
and can be offered to the waitlist, which only works if there is time left and
somebody waiting. The expected value of a call therefore counts two things:

    value = p * (1 - rr) * (1 - cancel_share)                -> visit kept
          + p * (1 - rr) * cancel_share * backfill_chance     -> slot reused

with backfill_chance = (1 - exp(-hours_left / 24)) * min(1, waiting / 2).
The desk has a limited number of calls per day, so the calls are ranked by
value and the top ones are selected.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CallCandidate:
    appointment_id: int
    p_no_show: float
    hours_until: float
    waiting_in_specialty: int
    confirmation: str        # none | sms_sent | confirmed | declined
    already_called: bool


@dataclass(frozen=True, slots=True)
class RankedCall:
    appointment_id: int
    value: float             # expected recovered visits (kept or reused)
    kept: float
    reused: float
    selected: bool
    reason: str


def backfill_chance(hours_until: float, waiting: int) -> float:
    if hours_until <= 0 or waiting <= 0:
        return 0.0
    return (1.0 - math.exp(-hours_until / 24.0)) * min(1.0, waiting / 2.0)


def call_value(c: CallCandidate, *, rr: float, cancel_share: float) -> tuple[float, float]:
    converted = c.p_no_show * (1.0 - rr)
    kept = converted * (1.0 - cancel_share)
    reused = converted * cancel_share * backfill_chance(c.hours_until, c.waiting_in_specialty)
    return kept, reused


def rank_calls(
    candidates: Sequence[CallCandidate], *, capacity: int, rr: float, cancel_share: float
) -> list[RankedCall]:
    if not 0 < rr <= 1:
        raise ValueError("rr must be in (0, 1]")
    if not 0 <= cancel_share <= 1:
        raise ValueError("cancel_share must be in [0, 1]")
    scored: list[tuple[float, float, float, CallCandidate]] = []
    excluded: list[RankedCall] = []
    for c in candidates:
        if c.confirmation in {"confirmed", "declined"} or c.already_called or c.hours_until <= 1:
            why = (
                "déjà confirmé" if c.confirmation == "confirmed"
                else "déjà annulé" if c.confirmation == "declined"
                else "déjà appelé" if c.already_called
                else "trop tard pour appeler"
            )
            excluded.append(RankedCall(c.appointment_id, 0.0, 0.0, 0.0, False, why))
            continue
        kept, reused = call_value(c, rr=rr, cancel_share=cancel_share)
        scored.append((kept + reused, kept, reused, c))
    scored.sort(key=lambda t: (-t[0], t[3].hours_until, t[3].appointment_id))
    ranked: list[RankedCall] = []
    for i, (value, kept, reused, c) in enumerate(scored):
        selected = i < capacity
        reason = f"risque {c.p_no_show:.0%}"
        if reused >= 0.01:
            reason += f", créneau réattribuable ({c.waiting_in_specialty} en attente)"
        ranked.append(RankedCall(c.appointment_id, value, kept, reused, selected, reason))
    return ranked + excluded

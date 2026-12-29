"""Which waitlisted patient gets a released slot first.

Order of precedence, stated so a doctor can check it:
1. medical priority set by the doctor (1 = urgent, 3 = routine);
2. patients already waiting longer than the delay recommended for their priority;
3. days waited, longest first;
4. request time, then id (stable tie-break).

A patient is eligible only if the slot is earlier than the appointment they
already hold, not before the date they said they are available, and, when the
slot is close (short notice), only if they accepted short-notice offers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

MAX_DELAY_DAYS = {1: 14, 2: 42, 3: 90}


@dataclass(frozen=True, slots=True)
class Candidate:
    entry_id: int
    priority: int
    requested_at: datetime
    earliest_date: date
    short_notice_ok: bool
    current_appointment_at: datetime | None


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    entry_id: int
    position: int
    days_waited: int
    overdue_days: int
    reason: str


def is_eligible(c: Candidate, slot_at: datetime, now: datetime, short_notice_hours: int) -> bool:
    if slot_at <= now:
        return False
    if slot_at.date() < c.earliest_date:
        return False
    if c.current_appointment_at is not None and slot_at >= c.current_appointment_at:
        return False
    hours_left = (slot_at - now).total_seconds() / 3600.0
    if hours_left < short_notice_hours and not c.short_notice_ok:
        return False
    return True


def rank(candidates: Sequence[Candidate], now: datetime) -> list[RankedCandidate]:
    rows = []
    for c in candidates:
        if c.priority not in MAX_DELAY_DAYS:
            raise ValueError(f"unknown priority {c.priority}")
        waited = max(0, (now - c.requested_at).days)
        overdue = max(0, waited - MAX_DELAY_DAYS[c.priority])
        rows.append((c.priority, -int(overdue > 0), -waited, c.requested_at, c.entry_id, waited, overdue))
    rows.sort()
    out = []
    for pos, (prio, _, _, _, entry_id, waited, overdue) in enumerate(rows, start=1):
        reason = f"priorité P{prio}, attend depuis {waited} j"
        if overdue:
            reason += f", dépasse de {overdue} j le délai recommandé ({MAX_DELAY_DAYS[prio]} j)"
        out.append(RankedCandidate(entry_id, pos, waited, overdue, reason))
    return out

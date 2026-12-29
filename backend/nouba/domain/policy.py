"""Settings the head of department can change, with their defaults and limits."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class Policy:
    call_capacity: int = 25          # calls the desk can make per day
    call_rr: float = 0.61            # no-show risk ratio after a targeted call (Oikonomidi 2023, median)
    call_cancel_share: float = 0.35  # share of "converted" patients who cancel instead of coming (assumption)
    standby_max: int = 2             # standby invitations per session, at most
    standby_alpha: float = 0.10      # accepted probability that more patients come than slots
    cost_idle: float = 1.0           # cost of one empty slot
    cost_overtime: float = 1.5       # cost of one patient seen in overtime
    offer_ttl_minutes: int = 120     # time a patient has to accept an offer
    offer_fanout: int = 3            # offers sent at once for one released slot
    short_notice_hours: int = 48     # below this delay, only volunteers for short notice are asked

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)

    @classmethod
    def from_row(cls, row: dict) -> "Policy":
        return cls(
            call_capacity=int(row["call_capacity"]),
            call_rr=float(row["call_rr"]),
            call_cancel_share=float(row["call_cancel_share"]),
            standby_max=int(row["standby_max"]),
            standby_alpha=float(row["standby_alpha"]),
            cost_idle=float(row["cost_idle"]),
            cost_overtime=float(row["cost_overtime"]),
            offer_ttl_minutes=int(row["offer_ttl_minutes"]),
            offer_fanout=int(row["offer_fanout"]),
            short_notice_hours=int(row["short_notice_hours"]),
        )

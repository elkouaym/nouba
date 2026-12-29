"""How many patients will actually come to a session, and how many standby
patients to invite.

Each booked patient i shows up with probability q_i (1 - predicted no-show).
The number of patients who come is a sum of independent Bernoulli variables with
different probabilities: a Poisson-binomial variable. Its exact distribution is
computed by dynamic programming in O(n^2), which is instant for a clinic session
(n <= 40).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


def poisson_binomial_pmf(probs: Sequence[float]) -> list[float]:
    """pmf[k] = P(exactly k successes) for independent trials with the given probabilities."""
    pmf = [1.0]
    for p in probs:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"probability out of range: {p}")
        nxt = [0.0] * (len(pmf) + 1)
        for k, mass in enumerate(pmf):
            if mass == 0.0:
                continue
            nxt[k] += mass * (1.0 - p)
            nxt[k + 1] += mass * p
        pmf = nxt
    return pmf


def convolve(a: Sequence[float], b: Sequence[float]) -> list[float]:
    out = [0.0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x == 0.0:
            continue
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


@dataclass(frozen=True, slots=True)
class Outlook:
    capacity: int
    expected_shows: float
    expected_idle: float          # E[max(capacity - shows, 0)]: slots that will stay empty
    expected_overflow: float      # E[max(shows - capacity, 0)]: patients seen in overtime
    p_overflow: float             # P(shows > capacity)
    p_at_least_one_idle: float    # P(shows < capacity)
    pmf: tuple[float, ...]


def outlook(show_probs: Sequence[float], capacity: int, extra_pmf: Sequence[float] | None = None) -> Outlook:
    if capacity < 0:
        raise ValueError("capacity must be >= 0")
    pmf = poisson_binomial_pmf(show_probs)
    if extra_pmf is not None:
        pmf = convolve(pmf, extra_pmf)
    expected = sum(k * m for k, m in enumerate(pmf))
    idle = sum(max(capacity - k, 0) * m for k, m in enumerate(pmf))
    over = sum(max(k - capacity, 0) * m for k, m in enumerate(pmf))
    p_over = sum(m for k, m in enumerate(pmf) if k > capacity)
    p_idle = sum(m for k, m in enumerate(pmf) if k < capacity)
    return Outlook(
        capacity=capacity,
        expected_shows=expected,
        expected_idle=idle,
        expected_overflow=over,
        p_overflow=p_over,
        p_at_least_one_idle=p_idle,
        pmf=tuple(pmf),
    )


@dataclass(frozen=True, slots=True)
class StandbyOption:
    invited: int
    expected_idle: float
    expected_overflow: float
    p_overflow: float
    cost: float
    allowed: bool


@dataclass(frozen=True, slots=True)
class StandbyAdvice:
    invite: int
    options: tuple[StandbyOption, ...]
    reason: str


def advise_standby(
    show_probs: Sequence[float],
    capacity: int,
    standby_show_probs: Sequence[float],
    *,
    max_invites: int,
    alpha: float,
    cost_idle: float,
    cost_overtime: float,
) -> StandbyAdvice:
    """Choose how many standby patients to invite (0..max_invites).

    Standby candidates are taken in the given order (best first). For each count k
    we compute the exact distribution of patients present, then the expected cost
    cost_idle * E[idle slots] + cost_overtime * E[patients beyond capacity].
    The cheapest k wins among those whose overflow probability stays <= alpha.
    """
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    if cost_idle <= 0 or cost_overtime <= 0:
        raise ValueError("costs must be positive")
    k_max = max(0, min(max_invites, len(standby_show_probs)))
    base = poisson_binomial_pmf(show_probs)
    options: list[StandbyOption] = []
    for k in range(k_max + 1):
        extra = poisson_binomial_pmf(standby_show_probs[:k])
        o = outlook([], capacity, extra_pmf=convolve(base, extra))
        options.append(
            StandbyOption(
                invited=k,
                expected_idle=o.expected_idle,
                expected_overflow=o.expected_overflow,
                p_overflow=o.p_overflow,
                cost=cost_idle * o.expected_idle + cost_overtime * o.expected_overflow,
                allowed=(k == 0) or (o.p_overflow <= alpha + 1e-12),
            )
        )
    allowed = [o for o in options if o.allowed]
    best = min(allowed, key=lambda o: (round(o.cost, 9), o.invited))
    if best.invited == 0:
        if k_max == 0:
            reason = "Aucun patient disponible à court délai dans la liste d'attente."
        elif options[0].expected_idle < 0.5:
            reason = "La séance devrait être complète : un renfort n'apporterait rien."
        else:
            reason = "Un renfort ferait dépasser le risque de débordement accepté."
    else:
        n = best.invited
        reason = (
            f"Inviter {n} renfort{'s' if n > 1 else ''} : {_fr(options[0].expected_idle)} créneau"
            f"{'x' if options[0].expected_idle >= 2 else ''} vide{'s' if options[0].expected_idle >= 2 else ''} "
            f"attendu{'s' if options[0].expected_idle >= 2 else ''} sans renfort, {_fr(best.expected_idle)} avec ; "
            f"risque de débordement {round(best.p_overflow * 100)} %."
        )
    return StandbyAdvice(invite=best.invited, options=tuple(options), reason=reason)


def _fr(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")

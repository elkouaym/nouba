"""Released slots, offers to the waitlist and the cascade they trigger.

The sequence for one cancellation:
1. `release` frees the slot and records a slot_release;
2. `dispatch` sends offers to the best-ranked eligible waitlisted patients;
3. the first patient who accepts wins (row lock + unique index); the others are told;
4. the winner's later appointment is released in turn, which starts step 2 again:
   one cancellation can move several patients to earlier dates.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import psycopg

from nouba.domain import waitlist as W
from nouba.domain.policy import Policy
from nouba.infra import messages as T
from nouba.infra.db import notify
from nouba.infra.security import new_token, token_hash
from nouba.services import audit

LIVE = ("booked", "confirmed")
MAX_CASCADE = 20


class SlotError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class OfferOutcome:
    status: str                  # accepted | taken | expired | declined
    appointment_id: int | None
    cascade_release_id: int | None


def load_policy(conn: psycopg.Connection[Any]) -> Policy:
    row = conn.execute("SELECT * FROM policy").fetchone()
    return Policy.from_row(row) if row else Policy()


def _session_info(conn: psycopg.Connection[Any], session_id: int) -> dict[str, Any]:
    return conn.execute(
        """SELECT s.id, s.starts_at, s.slot_minutes, s.specialty_id, sp.name_fr, sp.name_ar
             FROM clinic_session s JOIN specialty sp ON sp.id = s.specialty_id WHERE s.id = %s""",
        (session_id,),
    ).fetchone()


def slot_time(session: dict[str, Any], slot_index: int) -> datetime:
    return session["starts_at"] + timedelta(minutes=session["slot_minutes"] * slot_index)


def create_link(conn: psycopg.Connection[Any], *, now: datetime, expires: datetime,
                appointment_id: int | None = None, offer_id: int | None = None) -> str:
    token = new_token()
    conn.execute(
        """INSERT INTO patient_link (token_hash, appointment_id, offer_id, purpose, created_at, expires_at)
           VALUES (%s, %s, %s, %s, %s, %s)""",
        (token_hash(token), appointment_id, offer_id, "offer" if offer_id else "manage", now, expires),
    )
    return token


def add_message(conn: psycopg.Connection[Any], *, now: datetime, patient_id: str, kind: str, lang: str,
                body: str, link_path: str | None = None, appointment_id: int | None = None,
                offer_id: int | None = None) -> None:
    conn.execute(
        """INSERT INTO message (patient_id, appointment_id, offer_id, kind, language, body, link_path, created_at)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
        (patient_id, appointment_id, offer_id, kind, lang, body, link_path, now),
    )


class SlotService:
    def __init__(self, public_base_url: str) -> None:
        self.base = public_base_url

    # -- 1. release ---------------------------------------------------------
    def release(self, conn: psycopg.Connection[Any], appointment_id: int, *, cause: str, now: datetime,
                actor_kind: str, actor_id: str | None, parent_release_id: int | None = None,
                depth: int = 0) -> int | None:
        # Lock order everywhere: waitlist entry before appointment (see accept()).
        conn.execute(
            "SELECT id FROM waitlist_entry WHERE current_appointment_id = %s AND status = 'waiting' FOR UPDATE",
            (appointment_id,),
        )
        appt = conn.execute(
            """SELECT a.id, a.session_id, a.slot_index, a.status, a.patient_id, s.starts_at, p.language
                 FROM appointment a JOIN clinic_session s ON s.id = a.session_id
                 JOIN patient p ON p.id = a.patient_id
                WHERE a.id = %s FOR UPDATE OF a""",
            (appointment_id,),
        ).fetchone()
        if appt is None:
            raise SlotError("not_found", "Rendez-vous introuvable.")
        if appt["status"] not in LIVE:
            raise SlotError("not_live", "Ce rendez-vous n'est plus actif.")
        if appt["starts_at"] <= now:
            raise SlotError("too_late", "La séance a déjà commencé.")
        conn.execute(
            """UPDATE appointment SET status = 'cancelled', cancelled_at = %s, cancel_reason = %s,
                      confirmation = CASE WHEN %s = 'patient' THEN 'declined' ELSE confirmation END,
                      updated_at = %s
                WHERE id = %s""",
            (now, cause, cause, now, appointment_id),
        )
        if cause != "moved_earlier":
            conn.execute(
                """UPDATE waitlist_entry SET status = 'withdrawn'
                    WHERE current_appointment_id = %s AND status = 'waiting'""",
                (appointment_id,),
            )
        release_id = None
        if appt["slot_index"] is not None:
            release_id = conn.execute(
                """INSERT INTO slot_release (session_id, slot_index, from_appointment_id, cause, released_at,
                                            parent_release_id, cascade_depth)
                   VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                (appt["session_id"], appt["slot_index"], appointment_id, cause, now, parent_release_id, depth),
            ).fetchone()["id"]
        audit.record(conn, actor_kind=actor_kind, actor_id=actor_id, action="slot.release",
                     entity="appointment", entity_id=appointment_id,
                     details={"cause": cause, "release_id": release_id, "depth": depth})
        notify(conn, {"type": "slot.released", "session_id": appt["session_id"], "release_id": release_id})
        if release_id is not None:
            self.dispatch(conn, release_id, now=now)
        return release_id

    # -- 2. dispatch --------------------------------------------------------
    def dispatch(self, conn: psycopg.Connection[Any], release_id: int, *, now: datetime) -> list[int]:
        rel = conn.execute(
            "SELECT * FROM slot_release WHERE id = %s FOR UPDATE", (release_id,)
        ).fetchone()
        if rel is None or rel["status"] != "open":
            return []
        pending = conn.execute(
            "SELECT count(*) AS n FROM offer WHERE release_id = %s AND status = 'pending' AND expires_at > %s",
            (release_id, now),
        ).fetchone()["n"]
        if pending:
            return []
        session = _session_info(conn, rel["session_id"])
        at = slot_time(session, rel["slot_index"])
        if at <= now + timedelta(minutes=30):
            return []
        policy = load_policy(conn)
        rows = conn.execute(
            """SELECT w.id, w.priority, w.requested_at, w.earliest_date, w.short_notice_ok, w.patient_id,
                      cs.starts_at AS current_at, ca.slot_index AS current_slot, cs.slot_minutes AS current_minutes,
                      p.language
                 FROM waitlist_entry w
                 JOIN patient p ON p.id = w.patient_id
            LEFT JOIN appointment ca ON ca.id = w.current_appointment_id
            LEFT JOIN clinic_session cs ON cs.id = ca.session_id
                WHERE w.specialty_id = %s AND w.status = 'waiting'
                  AND NOT EXISTS (SELECT 1 FROM offer o WHERE o.waitlist_entry_id = w.id
                                   AND (o.release_id = %s OR (o.status = 'pending' AND o.expires_at > %s)))
                  AND NOT EXISTS (SELECT 1 FROM appointment x WHERE x.patient_id = w.patient_id
                                   AND x.session_id = %s AND x.status IN ('booked', 'confirmed'))""",
            (session["specialty_id"], release_id, now, rel["session_id"]),
        ).fetchall()
        candidates = []
        info = {}
        for r in rows:
            current_at = None
            if r["current_at"] is not None:
                current_at = r["current_at"] + timedelta(minutes=r["current_minutes"] * r["current_slot"])
            c = W.Candidate(r["id"], r["priority"], r["requested_at"], r["earliest_date"],
                            r["short_notice_ok"], current_at)
            if W.is_eligible(c, at, now, policy.short_notice_hours):
                candidates.append(c)
                info[r["id"]] = r
        ranked = W.rank(candidates, now)[: policy.offer_fanout]
        expires = min(now + timedelta(minutes=policy.offer_ttl_minutes), at - timedelta(minutes=30))
        offer_ids = []
        for rc in ranked:
            r = info[rc.entry_id]
            oid = conn.execute(
                """INSERT INTO offer (release_id, waitlist_entry_id, rank_position, rank_reason, created_at, expires_at)
                   VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
                (release_id, rc.entry_id, rc.position, rc.reason, now, expires),
            ).fetchone()["id"]
            token = create_link(conn, now=now, expires=expires, offer_id=oid)
            lang = r["language"]
            spec = session["name_ar"] if lang == "ar" else session["name_fr"]
            add_message(conn, now=now, patient_id=r["patient_id"], kind="offer", lang=lang,
                        body=T.offer(lang, spec, at, expires, f"{self.base}/o/{token}"),
                        link_path=f"/o/{token}", offer_id=oid)
            offer_ids.append(oid)
        if offer_ids:
            audit.record(conn, actor_kind="system", actor_id=None, action="offer.dispatch",
                         entity="slot_release", entity_id=release_id, details={"offers": offer_ids})
            notify(conn, {"type": "offer.sent", "session_id": rel["session_id"], "release_id": release_id})
        return offer_ids

    # -- 3. answer ----------------------------------------------------------
    def accept(self, conn: psycopg.Connection[Any], offer_id: int, *, now: datetime) -> OfferOutcome:
        head = conn.execute("SELECT release_id FROM offer WHERE id = %s", (offer_id,)).fetchone()
        if head is None:
            raise SlotError("not_found", "Proposition introuvable.")
        # Lock order: release, then offer. Every writer follows it, so no deadlock.
        rel = conn.execute("SELECT * FROM slot_release WHERE id = %s FOR UPDATE", (head["release_id"],)).fetchone()
        off = conn.execute("SELECT * FROM offer WHERE id = %s FOR UPDATE", (offer_id,)).fetchone()
        if off["status"] == "accepted":
            return OfferOutcome("accepted", rel["filled_appointment_id"], None)
        if off["status"] in ("lost",) or rel["status"] != "open":
            if off["status"] == "pending":
                conn.execute("UPDATE offer SET status = 'lost', responded_at = %s WHERE id = %s", (now, offer_id))
            return OfferOutcome("taken", None, None)
        if off["status"] != "pending":
            return OfferOutcome(off["status"], None, None)
        if off["expires_at"] <= now:
            conn.execute("UPDATE offer SET status = 'expired' WHERE id = %s", (offer_id,))
            return OfferOutcome("expired", None, None)
        entry = conn.execute(
            """SELECT w.*, p.language, ca.kind AS current_kind, ca.status AS current_status,
                      cs.starts_at AS current_session_at
                 FROM waitlist_entry w JOIN patient p ON p.id = w.patient_id
            LEFT JOIN appointment ca ON ca.id = w.current_appointment_id
            LEFT JOIN clinic_session cs ON cs.id = ca.session_id
                WHERE w.id = %s FOR UPDATE OF w""",
            (off["waitlist_entry_id"],),
        ).fetchone()
        if entry["status"] != "waiting":
            conn.execute("UPDATE offer SET status = 'lost', responded_at = %s WHERE id = %s", (now, offer_id))
            return OfferOutcome("taken", None, None)
        session = _session_info(conn, rel["session_id"])
        at = slot_time(session, rel["slot_index"])
        appt_id = conn.execute(
            """INSERT INTO appointment (session_id, slot_index, patient_id, kind, source, status, confirmation,
                                        booked_at, updated_at)
               VALUES (%s, %s, %s, %s, 'backfill', 'confirmed', 'confirmed', %s, %s) RETURNING id""",
            (rel["session_id"], rel["slot_index"], entry["patient_id"], entry["current_kind"] or "first", now, now),
        ).fetchone()["id"]
        conn.execute(
            "UPDATE slot_release SET status = 'filled', filled_at = %s, filled_appointment_id = %s WHERE id = %s",
            (now, appt_id, rel["id"]),
        )
        conn.execute("UPDATE offer SET status = 'accepted', responded_at = %s WHERE id = %s", (now, offer_id))
        losers = conn.execute(
            """UPDATE offer SET status = 'lost', responded_at = %s
                WHERE status = 'pending' AND (release_id = %s OR waitlist_entry_id = %s)
            RETURNING id, waitlist_entry_id, release_id""",
            (now, rel["id"], entry["id"]),
        ).fetchall()
        conn.execute("UPDATE waitlist_entry SET status = 'served', served_at = %s WHERE id = %s", (now, entry["id"]))
        lang = entry["language"]
        spec = session["name_ar"] if lang == "ar" else session["name_fr"]
        old_at = entry["current_session_at"] if entry["current_status"] in LIVE else None
        add_message(conn, now=now, patient_id=entry["patient_id"], kind="offer_result", lang=lang,
                    body=T.offer_won(lang, spec, at, old_at), appointment_id=appt_id, offer_id=offer_id)
        for lo in losers:
            if lo["release_id"] != rel["id"]:
                continue
            who = conn.execute(
                """SELECT p.id, p.language FROM waitlist_entry w JOIN patient p ON p.id = w.patient_id
                    WHERE w.id = %s""", (lo["waitlist_entry_id"],)).fetchone()
            add_message(conn, now=now, patient_id=who["id"], kind="offer_result", lang=who["language"],
                        body=T.offer_lost(who["language"], at), offer_id=lo["id"])
        audit.record(conn, actor_kind="patient", actor_id=None, action="offer.accept", entity="offer",
                     entity_id=offer_id, details={"appointment_id": appt_id, "release_id": rel["id"]})
        notify(conn, {"type": "offer.accepted", "session_id": rel["session_id"], "release_id": rel["id"]})
        # 4. cascade: the patient's later appointment is freed for the next person.
        cascade = None
        if entry["current_appointment_id"] and entry["current_status"] in LIVE and rel["cascade_depth"] < MAX_CASCADE:
            cascade = self.release(conn, entry["current_appointment_id"], cause="moved_earlier", now=now,
                                   actor_kind="system", actor_id=None, parent_release_id=rel["id"],
                                   depth=rel["cascade_depth"] + 1)
        return OfferOutcome("accepted", appt_id, cascade)

    def decline(self, conn: psycopg.Connection[Any], offer_id: int, *, now: datetime) -> str:
        off = conn.execute("SELECT release_id FROM offer WHERE id = %s", (offer_id,)).fetchone()
        if off is None:
            raise SlotError("not_found", "Proposition introuvable.")
        conn.execute("SELECT id FROM slot_release WHERE id = %s FOR UPDATE", (off["release_id"],))
        row = conn.execute(
            """UPDATE offer SET status = 'declined', responded_at = %s
                WHERE id = %s AND status = 'pending' RETURNING release_id""",
            (now, offer_id),
        ).fetchone()
        if row is None:
            return conn.execute("SELECT status FROM offer WHERE id = %s", (offer_id,)).fetchone()["status"]
        audit.record(conn, actor_kind="patient", actor_id=None, action="offer.decline", entity="offer",
                     entity_id=offer_id)
        self.dispatch(conn, row["release_id"], now=now)
        return "declined"

    # -- housekeeping -------------------------------------------------------
    def sweep(self, conn: psycopg.Connection[Any], *, now: datetime) -> dict[str, int]:
        """Expire late offers, re-dispatch their slots, and close releases whose session started."""
        expired = conn.execute(
            """UPDATE offer SET status = 'expired'
                WHERE status = 'pending' AND expires_at <= %s RETURNING release_id""",
            (now,),
        ).fetchall()
        lapsed = conn.execute(
            """UPDATE slot_release r SET status = 'lapsed'
                 FROM clinic_session s
                WHERE s.id = r.session_id AND r.status = 'open'
                  AND s.starts_at + make_interval(mins => s.slot_minutes * r.slot_index) <= %s
            RETURNING r.id""",
            (now,),
        ).fetchall()
        redispatched = 0
        for rid in {r["release_id"] for r in expired}:
            redispatched += len(self.dispatch(conn, rid, now=now))
        if expired or lapsed:
            notify(conn, {"type": "offers.swept"})
        return {"expired": len(expired), "lapsed": len(lapsed), "redispatched": redispatched}

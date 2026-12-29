"""Append-only journal of sensitive actions (who did what, on which record)."""

from __future__ import annotations

import json
from typing import Any

import psycopg


def record(conn: psycopg.Connection[Any], *, actor_kind: str, actor_id: str | None, action: str,
           entity: str, entity_id: object | None = None, details: dict[str, Any] | None = None) -> None:
    conn.execute(
        """INSERT INTO audit_log (actor_kind, actor_id, action, entity, entity_id, details)
           VALUES (%s, %s, %s, %s, %s, %s)""",
        (actor_kind, actor_id, action, entity, None if entity_id is None else str(entity_id),
         json.dumps(details or {}, default=str)),
    )

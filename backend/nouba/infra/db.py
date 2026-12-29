"""PostgreSQL access: one connection pool, explicit transactions, dict rows."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


class Database:
    def __init__(self, url: str, *, min_size: int = 1, max_size: int = 10) -> None:
        self.url = url
        self.pool = ConnectionPool(
            url,
            min_size=min_size,
            max_size=max_size,
            kwargs={"row_factory": dict_row, "autocommit": False},
            open=True,
            name="nouba",
        )

    def close(self) -> None:
        self.pool.close()

    @contextmanager
    def tx(self) -> Iterator[psycopg.Connection[dict[str, Any]]]:
        """A transaction: committed on success, rolled back on any exception."""
        with self.pool.connection() as conn:
            with conn.transaction():
                yield conn

    def fetch_all(self, sql: str, params: Any = None) -> list[dict[str, Any]]:
        with self.tx() as conn:
            return conn.execute(sql, params).fetchall()

    def fetch_one(self, sql: str, params: Any = None) -> dict[str, Any] | None:
        with self.tx() as conn:
            return conn.execute(sql, params).fetchone()


def notify(conn: psycopg.Connection[Any], event: dict[str, Any]) -> None:
    """Queue a NOTIFY; PostgreSQL delivers it only if the transaction commits."""
    import json

    conn.execute("SELECT pg_notify('nouba_events', %s)", (json.dumps(event, default=str),))

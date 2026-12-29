"""Minimal, ordered SQL migrations with checksums (no ORM needed)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import psycopg

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


def migrate(url: str, directory: Path = MIGRATIONS_DIR) -> list[str]:
    applied: list[str] = []
    with psycopg.connect(url, autocommit=False) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS schema_migration (
                   name text PRIMARY KEY,
                   sha256 text NOT NULL,
                   applied_at timestamptz NOT NULL DEFAULT now())"""
        )
        conn.execute("SELECT pg_advisory_xact_lock(7210001)")
        done = {r[0]: r[1] for r in conn.execute("SELECT name, sha256 FROM schema_migration")}
        for path in sorted(directory.glob("*.sql")):
            sql = path.read_text(encoding="utf-8")
            digest = hashlib.sha256(sql.encode()).hexdigest()
            if path.name in done:
                if done[path.name] != digest:
                    raise RuntimeError(f"Migration {path.name} was modified after being applied")
                continue
            conn.execute(sql)  # type: ignore[arg-type]
            conn.execute(
                "INSERT INTO schema_migration (name, sha256) VALUES (%s, %s)", (path.name, digest)
            )
            applied.append(path.name)
        conn.commit()
    return applied


def reset(url: str) -> None:
    """Drop everything. Used by the seed script and the test suite only."""
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS sim CASCADE")
        conn.execute("DROP SCHEMA IF EXISTS public CASCADE")
        conn.execute("CREATE SCHEMA public")


if __name__ == "__main__":  # pragma: no cover
    from nouba.config import Settings

    print(migrate(Settings.from_env().database_url) or "up to date")

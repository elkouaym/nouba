"""Application settings, read once from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True, slots=True)
class Settings:
    database_url: str
    model_dir: Path
    web_dist: Path
    public_base_url: str
    demo_mode: bool
    secure_cookies: bool
    session_hours: int
    timezone: str

    @classmethod
    def from_env(cls) -> "Settings":
        root = Path(__file__).resolve().parents[2]
        return cls(
            database_url=os.environ.get(
                "NOUBA_DATABASE_URL", "postgresql://nouba:nouba-dev@127.0.0.1:5433/nouba"
            ),
            model_dir=Path(os.environ.get("NOUBA_MODEL_DIR", str(root / "var" / "models"))),
            web_dist=Path(os.environ.get("NOUBA_WEB_DIST", str(root / "web" / "dist"))),
            public_base_url=os.environ.get("NOUBA_PUBLIC_BASE_URL", "http://127.0.0.1:8000").rstrip("/"),
            demo_mode=_bool("NOUBA_DEMO_MODE", True),
            secure_cookies=_bool("NOUBA_SECURE_COOKIES", False),
            session_hours=int(os.environ.get("NOUBA_SESSION_HOURS", "10")),
            timezone=os.environ.get("NOUBA_TIMEZONE", "Africa/Casablanca"),
        )

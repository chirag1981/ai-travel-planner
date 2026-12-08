import hashlib
import json
import logging
import os
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(".cache") / "trips.db"


def _get_db_path() -> Path:
    custom = os.environ.get("TRIP_DB_PATH")
    path = Path(custom) if custom else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_get_db_path(), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS trips (
            id TEXT PRIMARY KEY,
            destination TEXT NOT NULL,
            origin TEXT NOT NULL,
            duration_days INTEGER NOT NULL,
            budget_tier TEXT NOT NULL,
            currency TEXT NOT NULL DEFAULT 'INR',
            travelers INTEGER NOT NULL DEFAULT 2,
            data_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS itinerary_cache (
            cache_key TEXT PRIMARY KEY,
            data_json TEXT NOT NULL,
            expires_at REAL NOT NULL
        )
        """
    )
    return conn


def save_trip(trip_data: Dict[str, Any]) -> str:
    """Persist a generated trip to SQLite and return its short shareable ID."""
    trip_id = trip_data.get("trip_id") or uuid.uuid4().hex[:10]
    trip_data["trip_id"] = trip_id
    created_at = datetime.now(timezone.utc).isoformat()

    try:
        with _connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO trips
                    (id, destination, origin, duration_days, budget_tier, currency, travelers, data_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trip_id,
                    str(trip_data.get("destination", "")),
                    str(trip_data.get("origin", "")),
                    int(trip_data.get("duration_days", 1)),
                    str(trip_data.get("budget_tier", "MODERATE")),
                    str(trip_data.get("currency", "INR")),
                    int(trip_data.get("travelers", 2)),
                    json.dumps(trip_data, ensure_ascii=False),
                    created_at,
                ),
            )
    except Exception as e:
        logger.warning(f"Failed to save trip {trip_id}: {e}")

    return trip_id


def get_trip(trip_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a saved trip by ID from SQLite."""
    if not trip_id:
        return None
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT data_json FROM trips WHERE id = ?",
                (trip_id,),
            ).fetchone()
        if row:
            return json.loads(row["data_json"])
    except Exception as e:
        logger.warning(f"Failed to load trip {trip_id}: {e}")
    return None


def list_recent_trips(limit: int = 6) -> List[Dict[str, Any]]:
    """Return recent trip summaries for quick navigation."""
    try:
        with _connect() as conn:
            rows = conn.execute(
                """
                SELECT id, destination, origin, duration_days, budget_tier, currency, travelers, created_at
                FROM trips
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception as e:
        logger.warning(f"Failed to list recent trips: {e}")
        return []


def build_itinerary_cache_key(params: Dict[str, Any]) -> str:
    """Create a deterministic SHA-256 cache key from normalized trip parameters."""
    canonical = json.dumps(params, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_cached_itinerary(cache_key: str) -> Optional[Dict[str, Any]]:
    """Return cached itinerary payload if present and unexpired."""
    now = time.time()
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT data_json, expires_at FROM itinerary_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if not row:
                return None
            if row["expires_at"] < now:
                conn.execute("DELETE FROM itinerary_cache WHERE cache_key = ?", (cache_key,))
                return None
            return json.loads(row["data_json"])
    except Exception as e:
        logger.warning(f"Cache read error: {e}")
        return None


def set_cached_itinerary(cache_key: str, data: Dict[str, Any], ttl_seconds: int = 86400) -> None:
    """Store an itinerary payload in SQLite cache with TTL."""
    expires_at = time.time() + ttl_seconds
    try:
        with _connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO itinerary_cache (cache_key, data_json, expires_at)
                VALUES (?, ?, ?)
                """,
                (cache_key, json.dumps(data, ensure_ascii=False), expires_at),
            )
    except Exception as e:
        logger.warning(f"Cache write error: {e}")

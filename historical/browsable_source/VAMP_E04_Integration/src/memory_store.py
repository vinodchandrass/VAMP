import json
import math
import sqlite3
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

MEMORY_TYPES = {
    "SOFTWARE",
    "TEMPORAL_FACT",
    "USER_STATE",
    "PROCEDURAL",
    "REGULATORY",
    "STABLE_FACT"
}

DEPENDENCY_TYPES = {
    "DERIVED_FROM",
    "REQUIRES",
    "SHARED_SOURCE",
    "SHARED_DRIFT",
    "CONTRADICTS",
    "SUPERSEDES",
    "ASSOCIATED_WITH"
}

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def probability(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid probability")
    return value

@dataclass
class MemoryItem:

    key: str
    value: str
    memory_type: str

    written_at: str = field(default_factory=utc_now)
    confirmed_at: Optional[str] = None

    validity_probability: float = 0.5
    parameter_uncertainty: Optional[float] = None

    dependencies: list = field(default_factory=list)
    evidence: list = field(default_factory=list)

    lifecycle: str = "UNVERIFIED"
    future_utility: Optional[float] = None

    revision: int = 1
    superseded_by: Optional[str] = None

    def __post_init__(self):

        if self.memory_type not in MEMORY_TYPES:
            raise ValueError("Unknown memory type")

        self.validity_probability = probability(
            self.validity_probability
        )

class MemoryStore:

    def __init__(self, path):

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.db = sqlite3.connect(path)

        self.db.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                key TEXT PRIMARY KEY,
                payload TEXT NOT NULL
            )
        """)

        self.db.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_key TEXT NOT NULL,
                event TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                payload TEXT NOT NULL
            )
        """)

        self.db.commit()

    def _save(self, item, event):

        payload = json.dumps(
            asdict(item), sort_keys=True
        )

        with self.db:

            self.db.execute("""
                INSERT INTO memories(key, payload)
                VALUES (?, ?)
                ON CONFLICT(key)
                DO UPDATE SET payload=excluded.payload
            """, (item.key, payload))

            self.db.execute("""
                INSERT INTO history(
                    memory_key, event,
                    timestamp, payload
                )
                VALUES (?, ?, ?, ?)
            """, (
                item.key,
                event,
                utc_now(),
                payload
            ))

    def get(self, key):

        row = self.db.execute(
            "SELECT payload FROM memories WHERE key=?",
            (key,)
        ).fetchone()

        if row is None:
            raise KeyError(key)

        return MemoryItem(**json.loads(row[0]))

    def create(self, key, value, memory_type, prior=0.5):

        try:
            self.get(key)
        except KeyError:
            pass
        else:
            raise ValueError("Memory already exists")

        item = MemoryItem(
            key=key,
            value=value,
            memory_type=memory_type,
            validity_probability=prior
        )

        self._save(item, "CREATE")
        return item

    def add_dependency(
        self, key, target, relation,
        confidence=None
    ):

        if relation not in DEPENDENCY_TYPES:
            raise ValueError("Unknown dependency type")

        if key == target:
            raise ValueError("Self dependency")

        self.get(target)
        item = self.get(key)

        edge = {
            "target": target,
            "relation": relation,
            "confidence": (
                probability(confidence)
                if confidence is not None
                else None
            )
        }

        if edge not in item.dependencies:
            item.dependencies.append(edge)
            self._save(item, "ADD_DEPENDENCY")

        return item

    def record_evidence(
        self, key, outcome, source,
        gold_confirmed=False
    ):

        if outcome not in {
            "VALID", "INVALID", "UNKNOWN"
        }:
            raise ValueError("Unknown outcome")

        item = self.get(key)

        if item.lifecycle in {
            "SUPERSEDED", "ARCHIVED"
        }:
            raise ValueError("Inactive memory")

        event = {
            "outcome": outcome,
            "source": source,
            "gold_confirmed": bool(gold_confirmed),
            "timestamp": utc_now()
        }

        item.evidence.append(event)

        # Only independently adjudicated gold evidence
        # can directly establish a confirmed state.
        # Ordinary verifier outputs require Bayesian
        # updating in the decision-engine stage.

        if gold_confirmed:

            if outcome == "VALID":
                item.validity_probability = 1.0
                item.confirmed_at = event["timestamp"]
                item.lifecycle = "ACTIVE"

            elif outcome == "INVALID":
                item.validity_probability = 0.0
                item.lifecycle = "INVALIDATED"

        self._save(item, "RECORD_EVIDENCE")
        return item

    def update_belief(self, key, posterior):

        item = self.get(key)

        if item.lifecycle in {
            "SUPERSEDED", "ARCHIVED"
        }:
            raise ValueError("Inactive memory")

        item.validity_probability = probability(
            posterior
        )

        # Posterior inference does not establish
        # a new confirmed-valid timestamp.

        self._save(item, "UPDATE_BELIEF")
        return item

    def supersede(self, old_key, new_key):

        if old_key == new_key:
            raise ValueError("Cannot supersede itself")

        old = self.get(old_key)
        new = self.get(new_key)

        if old.lifecycle in {
            "SUPERSEDED", "ARCHIVED"
        }:
            raise ValueError("Old memory inactive")

        if new.lifecycle != "ACTIVE":
            raise ValueError(
                "Replacement must be validated"
            )

        old.lifecycle = "SUPERSEDED"
        old.superseded_by = new_key

        self._save(old, "SUPERSEDE")
        return old

    def archive(self, key):

        item = self.get(key)
        item.lifecycle = "ARCHIVED"

        self._save(item, "ARCHIVE")
        return item

    def candidates(self):

        rows = self.db.execute(
            "SELECT payload FROM memories ORDER BY key"
        ).fetchall()

        items = [
            MemoryItem(**json.loads(row[0]))
            for row in rows
        ]

        return [
            item for item in items
            if item.lifecycle in {
                "ACTIVE", "UNVERIFIED"
            }
        ]

    def history(self, key):

        rows = self.db.execute("""
            SELECT event, timestamp, payload
            FROM history
            WHERE memory_key=?
            ORDER BY id
        """, (key,)).fetchall()

        return [
            {
                "event": row[0],
                "timestamp": row[1],
                "payload": json.loads(row[2])
            }
            for row in rows
        ]

    def close(self):
        self.db.close()

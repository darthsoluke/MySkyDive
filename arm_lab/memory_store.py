"""Persistent SQLite long-term semantic memory across robot sessions."""

import json
import sqlite3
from pathlib import Path
from time import monotonic_ns

from world_model import TrackedObject, WorldModel

SCHEMA = """
CREATE TABLE IF NOT EXISTS object_memory (
    label TEXT PRIMARY KEY,
    track_id TEXT NOT NULL,
    pose_x REAL NOT NULL,
    pose_y REAL NOT NULL,
    pose_z REAL NOT NULL,
    cov_x REAL NOT NULL,
    cov_y REAL NOT NULL,
    cov_z REAL NOT NULL,
    confidence REAL NOT NULL,
    visibility TEXT NOT NULL,
    contained_in TEXT,
    supported_by TEXT,
    last_seen_seq INTEGER NOT NULL,
    last_seen_ns INTEGER NOT NULL,
    updated_ns INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS mechanism_memory (
    key TEXT PRIMARY KEY,
    state_json TEXT NOT NULL,
    updated_ns INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS failure_archive (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    op TEXT NOT NULL,
    object_label TEXT NOT NULL,
    stage TEXT NOT NULL,
    reason TEXT NOT NULL,
    pose_json TEXT,
    created_ns INTEGER NOT NULL
);
"""


class MemoryStore:
    """SQLite WAL-backed long-term memory for object locations, relations, and failures."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def save_world(self, world: WorldModel):
        now = monotonic_ns()
        with self.conn:
            for trk in world.tracks.values():
                self.conn.execute(
                    """
                    INSERT INTO object_memory (
                        label, track_id, pose_x, pose_y, pose_z,
                        cov_x, cov_y, cov_z, confidence, visibility,
                        contained_in, supported_by, last_seen_seq, last_seen_ns, updated_ns
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(label) DO UPDATE SET
                        track_id=excluded.track_id,
                        pose_x=excluded.pose_x,
                        pose_y=excluded.pose_y,
                        pose_z=excluded.pose_z,
                        cov_x=excluded.cov_x,
                        cov_y=excluded.cov_y,
                        cov_z=excluded.cov_z,
                        confidence=excluded.confidence,
                        visibility=excluded.visibility,
                        contained_in=excluded.contained_in,
                        supported_by=excluded.supported_by,
                        last_seen_seq=excluded.last_seen_seq,
                        last_seen_ns=excluded.last_seen_ns,
                        updated_ns=excluded.updated_ns
                    """,
                    (
                        trk.label,
                        trk.track_id,
                        trk.pose_mm[0],
                        trk.pose_mm[1],
                        trk.pose_mm[2],
                        trk.covariance_mm2[0],
                        trk.covariance_mm2[1],
                        trk.covariance_mm2[2],
                        trk.confidence,
                        trk.visibility,
                        trk.contained_in,
                        trk.supported_by,
                        trk.last_seen_seq,
                        trk.last_seen_ns,
                        now,
                    ),
                )
            for key, state in world.mechanisms.items():
                self.conn.execute(
                    """
                    INSERT INTO mechanism_memory (key, state_json, updated_ns)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        state_json=excluded.state_json,
                        updated_ns=excluded.updated_ns
                    """,
                    (key, json.dumps(state, ensure_ascii=False), now),
                )

    def load_world(self, world: WorldModel) -> int:
        rows = self.conn.execute(
            """
            SELECT label, track_id, pose_x, pose_y, pose_z,
                   cov_x, cov_y, cov_z, confidence, contained_in,
                   supported_by, last_seen_seq, last_seen_ns
            FROM object_memory
            """
        ).fetchall()
        for row in rows:
            world.upsert_memory(
                TrackedObject(
                    track_id=row[1],
                    label=row[0],
                    pose_mm=(float(row[2]), float(row[3]), float(row[4])),
                    covariance_mm2=(float(row[5]), float(row[6]), float(row[7])),
                    confidence=min(0.85, float(row[8])),
                    last_seen_seq=int(row[11]),
                    last_seen_ns=int(row[12]),
                    visibility="remembered",
                    contained_in=row[9],
                    supported_by=row[10],
                    held_by=None,
                )
            )
        for key, raw in self.conn.execute("SELECT key, state_json FROM mechanism_memory"):
            world.mechanisms[key] = json.loads(raw)
        return len(rows)

    def recall(self, label: str) -> dict | None:
        row = self.conn.execute(
            """
            SELECT label, track_id, pose_x, pose_y, pose_z, confidence,
                   visibility, contained_in, supported_by, updated_ns
            FROM object_memory WHERE label = ?
            """,
            (label,),
        ).fetchone()
        if row is None:
            return None
        return {
            "label": row[0],
            "track_id": row[1],
            "pose_mm": [row[2], row[3], row[4]],
            "confidence": row[5],
            "visibility": row[6],
            "contained_in": row[7],
            "supported_by": row[8],
            "updated_ns": row[9],
        }

    def record_failure(self, op: str, object_label: str, stage: str, reason: str, pose_mm=None):
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO failure_archive (op, object_label, stage, reason, pose_json, created_ns)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    op,
                    object_label,
                    stage,
                    reason,
                    json.dumps(list(pose_mm)) if pose_mm is not None else None,
                    monotonic_ns(),
                ),
            )

    def recent_failures(self, object_label: str | None = None, limit: int = 10) -> list[dict]:
        if object_label is None:
            rows = self.conn.execute(
                """
                SELECT op, object_label, stage, reason, pose_json, created_ns
                FROM failure_archive ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT op, object_label, stage, reason, pose_json, created_ns
                FROM failure_archive WHERE object_label = ? ORDER BY id DESC LIMIT ?
                """,
                (object_label, limit),
            ).fetchall()
        return [
            {
                "op": r[0],
                "object": r[1],
                "stage": r[2],
                "reason": r[3],
                "pose_mm": json.loads(r[4]) if r[4] else None,
                "created_ns": r[5],
            }
            for r in rows
        ]

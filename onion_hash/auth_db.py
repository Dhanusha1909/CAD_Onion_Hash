"""SQLite Asset Authentication Database & Hash-Chained IP Proof Ledger.

Implements the asset authentication workflow from Figure 1 & Section 5.3:
- Stores compact Onion-Hash fingerprints (uint16 bytes + dash-hex) linked to an
  owner identity, asset metadata, configuration, and binary SHA-256 digest.
- Verifies uploaded/candidate 3D models to detect:
    * AUTHENTIC (exact binary + perceptual match)
    * TAMPERED_OR_COUNTERFEIT (binary SHA-256 differs, perceptual similarity >= tau)
    * UNREGISTERED (no close perceptual match)
- Supports ranked similarity search across all 5 OH methods.
- Supports geometric slice-angle query search (Section 2.5 & 5.2, e.g. 90° -> 46340).
- Maintains a tamper-evident hash-chained ownership ledger (local blockchain
  simulation of smart-contract IP registration discussed in Section 5.3).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import OnionHashConfig, SimilarityMethod
from .core import OnionHashResult, compute_onion_hash
from .similarity import compare_hashes, slice_angle_to_hash_value


@dataclass
class AssetRecord:
    """Stored asset fingerprint entry."""

    asset_id: str
    name: str
    category: str
    owner: str
    angle_hash: list[int]
    distance_hash: list[int]
    angle_hex: str
    distance_hex: str
    byte_size: int
    file_sha256: str | None
    file_path: str | None
    config: dict[str, Any]
    created_at: float
    ledger_block_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "name": self.name,
            "category": self.category,
            "owner": self.owner,
            "angle_hash": self.angle_hash,
            "distance_hash": self.distance_hash,
            "angle_hex": self.angle_hex,
            "distance_hex": self.distance_hex,
            "byte_size": self.byte_size,
            "file_sha256": self.file_sha256,
            "file_path": self.file_path,
            "config": self.config,
            "created_at": self.created_at,
            "ledger_block_hash": self.ledger_block_hash,
        }


class AssetAuthDB:
    """SQLite-backed Onion-Hash asset registry and tamper-evident IP proof ledger."""

    def __init__(self, db_path: str | Path = "data/onion_hash_auth.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS assets (
                    asset_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    num_slices INTEGER NOT NULL,
                    angle_hash_json TEXT NOT NULL,
                    distance_hash_json TEXT NOT NULL,
                    angle_hash_bytes BLOB NOT NULL,
                    distance_hash_bytes BLOB NOT NULL,
                    angle_hex TEXT NOT NULL,
                    distance_hex TEXT NOT NULL,
                    byte_size INTEGER NOT NULL,
                    file_sha256 TEXT,
                    file_path TEXT,
                    config_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    ledger_block_hash TEXT
                );

                CREATE TABLE IF NOT EXISTS ip_ledger (
                    block_index INTEGER PRIMARY KEY AUTOINCREMENT,
                    prev_hash TEXT NOT NULL,
                    asset_id TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    angle_hex TEXT NOT NULL,
                    distance_hex TEXT NOT NULL,
                    file_sha256 TEXT,
                    timestamp REAL NOT NULL,
                    block_hash TEXT NOT NULL,
                    FOREIGN KEY (asset_id) REFERENCES assets(asset_id)
                );

                CREATE INDEX IF NOT EXISTS idx_assets_owner ON assets(owner);
                CREATE INDEX IF NOT EXISTS idx_assets_category ON assets(category);
                CREATE INDEX IF NOT EXISTS idx_assets_sha256 ON assets(file_sha256);
                """
            )

    @staticmethod
    def _compute_block_hash(
        prev_hash: str,
        asset_id: str,
        owner: str,
        angle_hex: str,
        distance_hex: str,
        file_sha256: str | None,
        timestamp: float,
    ) -> str:
        payload = json.dumps(
            {
                "prev_hash": prev_hash,
                "asset_id": asset_id,
                "owner": owner,
                "angle_hex": angle_hex,
                "distance_hex": distance_hex,
                "file_sha256": file_sha256 or "",
                "timestamp": f"{timestamp:.6f}",
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> AssetRecord:
        return AssetRecord(
            asset_id=row["asset_id"],
            name=row["name"],
            category=row["category"],
            owner=row["owner"],
            angle_hash=json.loads(row["angle_hash_json"]),
            distance_hash=json.loads(row["distance_hash_json"]),
            angle_hex=row["angle_hex"],
            distance_hex=row["distance_hex"],
            byte_size=int(row["byte_size"]),
            file_sha256=row["file_sha256"],
            file_path=row["file_path"],
            config=json.loads(row["config_json"]),
            created_at=float(row["created_at"]),
            ledger_block_hash=row["ledger_block_hash"],
        )

    def register_hash(
        self,
        oh_result: OnionHashResult,
        name: str,
        owner: str,
        category: str = "uncategorized",
        file_path: str | None = None,
        asset_id: str | None = None,
    ) -> AssetRecord:
        """Register an already-computed OnionHashResult and append an IP ledger proof."""
        aid = asset_id or f"OH-{uuid.uuid4().hex[:10].upper()}"
        now = time.time()

        with self._connect() as conn:
            last = conn.execute(
                "SELECT block_hash FROM ip_ledger ORDER BY block_index DESC LIMIT 1"
            ).fetchone()
            prev_hash = last["block_hash"] if last else "0" * 64
            block_hash = self._compute_block_hash(
                prev_hash=prev_hash,
                asset_id=aid,
                owner=owner,
                angle_hex=oh_result.angle_hex,
                distance_hex=oh_result.distance_hex,
                file_sha256=oh_result.file_sha256,
                timestamp=now,
            )

            conn.execute(
                """
                INSERT INTO assets (
                    asset_id, name, category, owner, num_slices,
                    angle_hash_json, distance_hash_json,
                    angle_hash_bytes, distance_hash_bytes,
                    angle_hex, distance_hex, byte_size,
                    file_sha256, file_path, config_json,
                    created_at, ledger_block_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    name,
                    category,
                    owner,
                    len(oh_result.angle_hash),
                    json.dumps(oh_result.angle_hash),
                    json.dumps(oh_result.distance_hash),
                    oh_result.angle_bytes,
                    oh_result.distance_bytes,
                    oh_result.angle_hex,
                    oh_result.distance_hex,
                    oh_result.byte_size,
                    oh_result.file_sha256,
                    file_path,
                    json.dumps(oh_result.config.to_dict()),
                    now,
                    block_hash,
                ),
            )
            conn.execute(
                """
                INSERT INTO ip_ledger (
                    prev_hash, asset_id, owner, angle_hex, distance_hex,
                    file_sha256, timestamp, block_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prev_hash,
                    aid,
                    owner,
                    oh_result.angle_hex,
                    oh_result.distance_hex,
                    oh_result.file_sha256,
                    now,
                    block_hash,
                ),
            )

        return AssetRecord(
            asset_id=aid,
            name=name,
            category=category,
            owner=owner,
            angle_hash=list(oh_result.angle_hash),
            distance_hash=list(oh_result.distance_hash),
            angle_hex=oh_result.angle_hex,
            distance_hex=oh_result.distance_hex,
            byte_size=oh_result.byte_size,
            file_sha256=oh_result.file_sha256,
            file_path=file_path,
            config=oh_result.config.to_dict(),
            created_at=now,
            ledger_block_hash=block_hash,
        )

    def register_model(
        self,
        source: str | Path,
        owner: str,
        name: str | None = None,
        category: str = "uncategorized",
        config: OnionHashConfig | None = None,
        asset_id: str | None = None,
    ) -> AssetRecord:
        """Hash a 3D model file and register it with an owner in the database."""
        path = Path(source)
        oh = compute_onion_hash(path, config=config)
        return self.register_hash(
            oh_result=oh,
            name=name or path.stem,
            owner=owner,
            category=category,
            file_path=str(path),
            asset_id=asset_id,
        )

    def list_assets(self, owner: str | None = None, category: str | None = None) -> list[AssetRecord]:
        """List registered assets with optional filtering."""
        query = "SELECT * FROM assets"
        clauses: list[str] = []
        params: list[Any] = []
        if owner:
            clauses.append("owner = ?")
            params.append(owner)
        if category:
            clauses.append("category = ?")
            params.append(category)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_asset(self, asset_id: str) -> AssetRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM assets WHERE asset_id = ?", (asset_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def delete_asset(self, asset_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM assets WHERE asset_id = ?", (asset_id,))
            return cur.rowcount > 0

    def verify_hash(
        self,
        candidate: OnionHashResult,
        method: SimilarityMethod | str = SimilarityMethod.OH_LD,
        tau: float = 0.8,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Verify a candidate Onion-Hash against all same-length assets in the registry.

        Distinguishes:
        - AUTHENTIC_EXACT: SHA-256 matches registered file identically.
        - COUNTERFEIT_OR_TAMPERED: Binary SHA-256 differs, yet perceptual similarity > tau.
        - UNREGISTERED: No registered asset exceeds similarity threshold tau.
        """
        m = SimilarityMethod(method)
        n_slices = len(candidate.angle_hash)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM assets WHERE num_slices = ?", (n_slices,)
            ).fetchall()

        matches: list[dict[str, Any]] = []
        for row in rows:
            rec = self._row_to_record(row)
            comp = compare_hashes(
                candidate,
                (rec.angle_hash, rec.distance_hash),
                threshold_t=candidate.config.threshold_t,
                tau=tau,
            )
            score = comp.score_for(m)
            sha_match = bool(
                candidate.file_sha256
                and rec.file_sha256
                and candidate.file_sha256 == rec.file_sha256
            )
            matches.append(
                {
                    "asset": rec.to_dict(),
                    "score": round(score, 6),
                    "metrics": comp.to_dict(),
                    "sha256_match": sha_match,
                    "flagged": bool(sha_match or score > tau),
                }
            )

        matches.sort(key=lambda x: x["score"], reverse=True)
        top_matches = matches[:top_k]

        if top_matches:
            best = top_matches[0]
            if best["sha256_match"]:
                verdict = "AUTHENTIC_EXACT"
                explanation = (
                    f"Exact binary SHA-256 and perceptual hash match with registered asset "
                    f"'{best['asset']['name']}' owned by {best['asset']['owner']}."
                )
            elif best["score"] > tau:
                verdict = "COUNTERFEIT_OR_TAMPERED"
                explanation = (
                    f"Binary SHA-256 differs, but perceptual similarity ({m.value}={best['score']*100:.1f}%) "
                    f"exceeds threshold tau={tau:.2f}. Flagged as potential tampered/re-uploaded copy of "
                    f"'{best['asset']['name']}' owned by {best['asset']['owner']}."
                )
            else:
                verdict = "UNREGISTERED"
                explanation = (
                    f"No registered asset exceeded similarity threshold tau={tau:.2f} "
                    f"(closest: {best['score']*100:.1f}%)."
                )
        else:
            verdict = "UNREGISTERED"
            explanation = f"No registered assets with N={n_slices} slices in database."

        return {
            "verdict": verdict,
            "explanation": explanation,
            "method": m.value,
            "tau": tau,
            "candidate_hash": candidate.to_dict(include_layers=False),
            "matches": top_matches,
        }

    def query_by_slice_angle(
        self,
        angle_degrees: float,
        tolerance_degrees: float = 5.0,
        slice_index: int | None = None,
    ) -> list[dict[str, Any]]:
        """Geometric search by slice angle value (Sections 2.5 & 5.2).

        Example: angle_degrees=90.0 queries models containing ~46340 slice values.
        """
        lo_val = slice_angle_to_hash_value(max(0.0, angle_degrees - tolerance_degrees))
        hi_val = slice_angle_to_hash_value(min(180.0, angle_degrees + tolerance_degrees))
        target_val = slice_angle_to_hash_value(angle_degrees)

        hits: list[dict[str, Any]] = []
        for rec in self.list_assets():
            vals = rec.angle_hash
            indices = [slice_index] if slice_index is not None else list(range(len(vals)))
            matched_slices = [
                {"slice_index": i, "hash_value": vals[i], "delta": abs(vals[i] - target_val)}
                for i in indices
                if 0 <= i < len(vals) and lo_val <= vals[i] <= hi_val
            ]
            if matched_slices:
                hits.append(
                    {
                        "asset": rec.to_dict(),
                        "target_hash_value": target_val,
                        "range": [lo_val, hi_val],
                        "matched_slices": matched_slices,
                        "match_count": len(matched_slices),
                    }
                )
        hits.sort(key=lambda h: (-h["match_count"], min(s["delta"] for s in h["matched_slices"])))
        return hits

    def get_ledger(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM ip_ledger ORDER BY block_index ASC").fetchall()
        return [dict(r) for r in rows]

    def verify_ledger_integrity(self) -> dict[str, Any]:
        """Recompute every block hash and verify the unbroken SHA-256 chain."""
        blocks = self.get_ledger()
        expected_prev = "0" * 64
        for b in blocks:
            if b["prev_hash"] != expected_prev:
                return {
                    "valid": False,
                    "num_blocks": len(blocks),
                    "broken_at": b["block_index"],
                    "reason": "prev_hash mismatch",
                }
            recomputed = self._compute_block_hash(
                prev_hash=b["prev_hash"],
                asset_id=b["asset_id"],
                owner=b["owner"],
                angle_hex=b["angle_hex"],
                distance_hex=b["distance_hex"],
                file_sha256=b["file_sha256"],
                timestamp=float(b["timestamp"]),
            )
            if recomputed != b["block_hash"]:
                return {
                    "valid": False,
                    "num_blocks": len(blocks),
                    "broken_at": b["block_index"],
                    "reason": "block_hash mismatch (record modified)",
                }
            expected_prev = b["block_hash"]

        return {
            "valid": True,
            "num_blocks": len(blocks),
            "head_hash": expected_prev if blocks else None,
        }

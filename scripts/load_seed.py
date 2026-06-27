#!/usr/bin/env python3
"""Load reviewed seed data into the booktalk SQLite database.

Input format is JSON:

{
  "characters": [{"id": "...", "display_name": "..."}],
  "aliases": [{"character_id": "...", "alias": "..."}],
  "locations": [...],
  ...
}

Rows are inserted in dependency order. Tables with `source` and `reviewed`
columns default to source='seed' and reviewed=1 unless explicitly supplied.
The loader uses update-or-insert semantics so correcting a seed JSON file and
rerunning it updates the DB without deleting dependent rows.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "booktalk.sqlite"

TABLE_ORDER = [
    "books",
    "locations",
    "factions",
    "characters",
    "aliases",
    "items",
    "events",
    "character_arcs",
    "character_relationships",
    "character_factions",
    "character_locations",
    "event_participants",
    "event_locations",
    "item_history",
]

# Conflict targets for generic UPSERT. These mirror schema PK/UNIQUE constraints.
CONFLICT_TARGETS = {
    "books": ["book_order"],
    "characters": ["id"],
    "aliases": ["character_id", "alias"],
    "locations": ["id"],
    "factions": ["id"],
    "items": ["id"],
    "events": ["id"],
    "character_arcs": ["character_id", "book", "chapter_range"],
    "character_relationships": ["character_a_id", "character_b_id", "relationship_type", "book"],
    "character_factions": ["character_id", "faction_id", "book"],
    "character_locations": ["character_id", "location_id", "association_type", "book"],
    "event_participants": ["event_id", "character_id"],
    "event_locations": ["event_id", "location_id"],
    "item_history": ["item_id", "character_id", "relation", "book"],
}


def load_json(path: Path) -> dict[str, list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Seed file root must be a JSON object mapping table names to row arrays")
    for table, rows in data.items():
        if table not in TABLE_ORDER:
            raise ValueError(f"Unknown or unsupported seed table: {table}")
        if not isinstance(rows, list):
            raise ValueError(f"Seed table {table!r} must contain a list of row objects")
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"Seed row {table}[{i}] must be an object")
    return data


def table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    if not rows:
        raise ValueError(f"Table does not exist in database: {table}")
    return {r[1] for r in rows}


def normalize_row(row: dict[str, Any], columns: set[str]) -> dict[str, Any]:
    out = dict(row)
    if "source" in columns and "source" not in out:
        out["source"] = "seed"
    if "reviewed" in columns and "reviewed" not in out:
        out["reviewed"] = 1
    unknown = sorted(set(out) - columns)
    if unknown:
        raise ValueError(f"Unknown columns: {unknown}")
    return out


def execute_upsert(conn: sqlite3.Connection, table: str, row: dict[str, Any]) -> None:
    """Update matching conflict-target row, else insert.

    We do this manually instead of relying solely on SQLite ON CONFLICT because
    several schema uniqueness targets include nullable columns (for example
    character_arcs.chapter_range). SQLite treats NULL values as distinct for
    UNIQUE constraints, so native ON CONFLICT would not catch reruns of seed rows
    with null optional fields.
    """
    cols = list(row.keys())
    target = CONFLICT_TARGETS[table]
    missing = [c for c in target if c not in row]
    if missing:
        raise ValueError(f"{table} row missing conflict-target columns: {missing}")

    where = " AND ".join(f"{c} IS ?" for c in target)
    existing = conn.execute(
        f"SELECT rowid FROM {table} WHERE {where} LIMIT 1",
        [row[c] for c in target],
    ).fetchone()

    if existing:
        update_cols = [c for c in cols if c not in target and c != "id"]
        if update_cols:
            set_clause = ", ".join(f"{c}=?" for c in update_cols)
            conn.execute(
                f"UPDATE {table} SET {set_clause} WHERE rowid=?",
                [row[c] for c in update_cols] + [existing[0]],
            )
        return

    placeholders = ", ".join(["?"] * len(cols))
    quoted_cols = ", ".join(cols)
    conn.execute(
        f"INSERT INTO {table} ({quoted_cols}) VALUES ({placeholders})",
        [row[c] for c in cols],
    )


def load_seed(conn: sqlite3.Connection, seed: dict[str, list[dict[str, Any]]], dry_run: bool = False) -> dict[str, int]:
    counts: dict[str, int] = {}
    conn.execute("PRAGMA foreign_keys = ON")
    with conn:
        for table in TABLE_ORDER:
            rows = seed.get(table, [])
            if not rows:
                continue
            columns = table_columns(conn, table)
            for row in rows:
                normalized = normalize_row(row, columns)
                execute_upsert(conn, table, normalized)
            counts[table] = len(rows)
        if dry_run:
            conn.rollback()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed_file", type=Path, help="JSON seed file to load")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite database path")
    parser.add_argument("--dry-run", action="store_true", help="Validate without committing")
    args = parser.parse_args()

    seed = load_json(args.seed_file)
    conn = sqlite3.connect(args.db)
    try:
        counts = load_seed(conn, seed, dry_run=args.dry_run)
        fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        conn.close()

    mode = "Validated" if args.dry_run else "Loaded"
    print(f"{mode} {args.seed_file} into {args.db}")
    for table in TABLE_ORDER:
        if table in counts:
            print(f"  {table}: {counts[table]}")
    print(f"foreign_key_check: {fk_errors}")
    if fk_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

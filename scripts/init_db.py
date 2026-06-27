#!/usr/bin/env python3
"""Initialize the booktalk SQLite database."""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "booktalk.sqlite"
DEFAULT_SCHEMA = ROOT / "schema" / "schema.sql"


def init_db(db_path: Path = DEFAULT_DB, schema_path: Path = DEFAULT_SCHEMA) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema = schema_path.read_text(encoding="utf-8")
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(schema)
        conn.commit()
        fk_state = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )]
    finally:
        conn.close()
    print(f"Initialized {db_path}")
    print(f"Foreign keys enabled during init: {fk_state}")
    print(f"Tables ({len(tables)}): " + ", ".join(tables))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite database path")
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA, help="Schema SQL path")
    args = parser.parse_args()
    init_db(args.db, args.schema)


if __name__ == "__main__":
    main()

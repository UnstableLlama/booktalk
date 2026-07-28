#!/usr/bin/env python3
"""Sync training JSONL rows into the other two durable copies.

Every finalized row exists in three places, and an in-place row edit (a review
rewrite, a length repair) must be patched into all of them, not just the JSONL:

    1. the training JSONL                                        (the deliverable)
    2. intermediates/<prefix>_<id>/formatting.txt                (per-chunk artifact)
    3. raw_extractions.raw_json where extraction_type='formatting'   (SQLite)

This script makes the two derived copies match the JSONL for any set of rows.
The derived object is the JSONL row minus ``metadata.reviewed``, which is a
JSONL-only annotation.

    python3 scripts/sync_durable_copies.py --rows 31-35              # dry run
    python3 scripts/sync_durable_copies.py --rows 31-35 --apply
    python3 scripts/sync_durable_copies.py --reprocessed --apply
"""

import argparse
import json
import shutil
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JSONL = ROOT / "output" / "training.jsonl"
DEFAULT_DB = ROOT / "data" / "booktalk.sqlite"
DEFAULT_PREFIX = "chunk"


def derived(row):
    """The object the artifact and DB copies should hold for this row."""
    obj = json.loads(json.dumps(row))
    obj.get("metadata", {}).pop("reviewed", None)
    return obj


def assistant_words(row):
    return sum(
        len(m["content"].split()) for m in row["messages"] if m["role"] == "assistant"
    )


def chunk_id_of(row):
    md = row.get("metadata", {})
    cid = md.get("global_chunk_id")
    if cid is None:
        cid = md.get("source_chunk_index")
    return int(cid)


def parse_rows(spec):
    out = set()
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--prefix", default=DEFAULT_PREFIX, help="Filename prefix used by chunk_source.py / process_chunks.py")
    ap.add_argument("--rows", help="chunk ids, e.g. 31-35 or 6-10,26-30")
    ap.add_argument(
        "--reprocessed",
        action="store_true",
        help="every row carrying metadata.reprocessed",
    )
    ap.add_argument("--apply", action="store_true", help="write; otherwise dry run")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.jsonl)]

    if args.reprocessed:
        targets = [r for r in rows if r["metadata"].get("reprocessed")]
    elif args.rows:
        want = set(parse_rows(args.rows))
        targets = [r for r in rows if chunk_id_of(r) in want]
    else:
        ap.error("pass --rows or --reprocessed")

    print(f"{len(targets)} target rows\n")

    con = sqlite3.connect(args.db)
    if args.apply:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        shutil.copy2(args.db, f"{args.db}.bak.sync_{stamp}")
        print(f"DB backed up -> {args.db.name}.bak.sync_{stamp}\n")

    changed_f = changed_d = 0
    for row in targets:
        cid = chunk_id_of(row)
        want = derived(row)
        jw = assistant_words(row)

        path = ROOT / "intermediates" / f"{args.prefix}_{cid:06d}" / "formatting.txt"
        cur = json.loads(path.read_text()) if path.exists() else None
        fstale = cur != want
        if fstale:
            changed_f += 1
            if args.apply:
                path.write_text(json.dumps(want, ensure_ascii=False, indent=2))

        db_row = con.execute(
            "select raw_json from raw_extractions "
            "where chunk_id=? and extraction_type='formatting'",
            (cid,),
        ).fetchone()
        dstale = db_row is None or json.loads(db_row[0]) != want
        if dstale:
            changed_d += 1
            if args.apply:
                con.execute(
                    "update raw_extractions set raw_json=? "
                    "where chunk_id=? and extraction_type='formatting'",
                    (json.dumps(want, ensure_ascii=False), cid),
                )

        mark = f"{'F' if fstale else '.'}{'D' if dstale else '.'}"
        print(f"  chunk {cid:>4} {jw:>5}w  {mark}")

    if args.apply:
        con.commit()
    print(f"\nformatting.txt {'patched' if args.apply else 'stale'}: {changed_f}")
    print(f"raw_extractions {'patched' if args.apply else 'stale'}: {changed_d}")
    print("foreign_key_check:", con.execute("pragma foreign_key_check").fetchall() or "clean")
    if not args.apply:
        print("\ndry run - nothing written. re-run with --apply")


if __name__ == "__main__":
    main()

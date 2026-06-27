#!/usr/bin/env python3
"""Stream a source book into natural-boundary chunk files and SQLite index rows."""
from __future__ import annotations

import argparse
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "sources" / "book.txt"
DEFAULT_DB = ROOT / "data" / "booktalk.sqlite"
DEFAULT_CHUNKS_DIR = ROOT / "chunks"
DEFAULT_BOOK = "Unknown"
DEFAULT_BOOK_ORDER = 1
DEFAULT_PREFIX = "chunk"

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
CHAPTER_RE = re.compile(
    r"^(?:PROLOGUE|EPILOGUE|BOOK\b.+|CHAPTER\b.+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Chunk:
    source_file: str
    book: str
    book_order: int
    start_line: int
    end_line: int
    start_char: int
    end_char: int
    token_count: int
    chapter: str | None
    text: str


def estimate_tokens(text: str) -> int:
    return len(TOKEN_RE.findall(text))


def is_major_heading(line: str) -> bool:
    return bool(CHAPTER_RE.match(line.strip()))


def is_scene_marker(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if stripped in {"*", "* * *", "***", "#"}:
        return True
    return False


def should_split_before(line: str, token_count: int, min_tokens: int) -> bool:
    return token_count >= min_tokens and is_major_heading(line)


def iter_chunks(
    lines: Iterable[str],
    *,
    source_file: str,
    book: str = DEFAULT_BOOK,
    book_order: int = DEFAULT_BOOK_ORDER,
    min_tokens: int = 2000,
    max_tokens: int = 8000,
) -> Iterator[Chunk]:
    """Yield chunks from a forward-only line stream.

    Splits before chapter/book/prologue/epilogue headings once the current
    chunk has reached min_tokens. Splits after blank/scene-marker lines once
    min_tokens is reached. Forces a split at line boundary after max_tokens.
    """
    buffer: list[str] = []
    start_line = 1
    start_char = 0
    current_char = 0
    current_chapter: str | None = None
    token_count = 0

    def make_chunk(end_line: int, end_char: int) -> Chunk:
        text = "".join(buffer)
        return Chunk(
            source_file=source_file,
            book=book,
            book_order=book_order,
            start_line=start_line,
            end_line=end_line,
            start_char=start_char,
            end_char=end_char,
            token_count=estimate_tokens(text),
            chapter=current_chapter,
            text=text,
        )

    for line_no, line in enumerate(lines, 1):
        if buffer and should_split_before(line, token_count, min_tokens):
            yield make_chunk(line_no - 1, current_char)
            buffer = []
            start_line = line_no
            start_char = current_char
            token_count = 0

        if is_major_heading(line):
            current_chapter = line.strip()

        buffer.append(line)
        current_char += len(line)
        token_count += estimate_tokens(line)

        if buffer and token_count >= min_tokens and is_scene_marker(line):
            yield make_chunk(line_no, current_char)
            buffer = []
            start_line = line_no + 1
            start_char = current_char
            token_count = 0
        elif buffer and token_count >= max_tokens:
            yield make_chunk(line_no, current_char)
            buffer = []
            start_line = line_no + 1
            start_char = current_char
            token_count = 0

    if buffer:
        yield make_chunk(start_line + len(buffer) - 1, current_char)


def init_chunk_tables(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS generation_log (
            chunk_index INTEGER PRIMARY KEY,
            source_file TEXT,
            book TEXT,
            book_order INTEGER,
            emotion TEXT,
            archetype TEXT,
            characters_used TEXT,
            locations_referenced TEXT,
            new_entities_created TEXT,
            training_example_id TEXT,
            status TEXT DEFAULT 'generated',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunk_index (
            chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_file TEXT NOT NULL,
            book TEXT,
            book_order INTEGER,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            start_char INTEGER,
            end_char INTEGER,
            token_count INTEGER,
            chapter TEXT,
            status TEXT DEFAULT 'pending',
            processed_at TIMESTAMP,
            generation_log_chunk_index INTEGER REFERENCES generation_log(chunk_index),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(source_file, start_line, end_line)
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunk_index_status ON chunk_index(status, chunk_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunk_index_source_lines ON chunk_index(source_file, start_line, end_line)")
    conn.commit()


def persist_chunk(conn: sqlite3.Connection, chunk: Chunk, chunks_dir: Path, prefix: str = DEFAULT_PREFIX) -> int:
    chunks_dir.mkdir(parents=True, exist_ok=True)
    conn.execute("PRAGMA foreign_keys = ON")
    row = conn.execute(
        "SELECT chunk_id FROM chunk_index WHERE source_file=? AND start_line=? AND end_line=?",
        (chunk.source_file, chunk.start_line, chunk.end_line),
    ).fetchone()
    if row:
        chunk_id = int(row[0])
    else:
        cur = conn.execute(
            """
            INSERT INTO chunk_index
            (source_file, book, book_order, start_line, end_line, start_char, end_char,
             token_count, chapter, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
            """,
            (
                chunk.source_file,
                chunk.book,
                chunk.book_order,
                chunk.start_line,
                chunk.end_line,
                chunk.start_char,
                chunk.end_char,
                chunk.token_count,
                chunk.chapter,
            ),
        )
        chunk_id = int(cur.lastrowid)
        conn.commit()

    chunk_path = chunks_dir / f"{prefix}_{chunk_id:06d}.txt"
    chunk_path.write_text(chunk.text, encoding="utf-8")
    return chunk_id


def chunk_source(
    source: Path,
    db_path: Path,
    chunks_dir: Path,
    *,
    book: str = DEFAULT_BOOK,
    book_order: int = DEFAULT_BOOK_ORDER,
    prefix: str = DEFAULT_PREFIX,
    min_tokens: int = 2000,
    max_tokens: int = 8000,
    max_chunks: int | None = None,
    dry_run: bool = False,
) -> list[Chunk]:
    conn = sqlite3.connect(db_path)
    init_chunk_tables(conn)
    emitted: list[Chunk] = []
    try:
        with source.open("r", encoding="utf-8", errors="replace") as f:
            for chunk in iter_chunks(
                f,
                source_file=str(source),
                book=book,
                book_order=book_order,
                min_tokens=min_tokens,
                max_tokens=max_tokens,
            ):
                emitted.append(chunk)
                if not dry_run:
                    persist_chunk(conn, chunk, chunks_dir, prefix=prefix)
                if max_chunks is not None and len(emitted) >= max_chunks:
                    break
    finally:
        conn.close()
    return emitted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS_DIR)
    parser.add_argument("--book", default=DEFAULT_BOOK, help="Book/source title stored as chunk metadata")
    parser.add_argument("--book-order", type=int, default=DEFAULT_BOOK_ORDER, help="Order of this book within a series")
    parser.add_argument("--prefix", default=DEFAULT_PREFIX, help="Filename prefix for emitted chunk files (e.g. mybook -> mybook_000001.txt)")
    parser.add_argument("--min-tokens", type=int, default=2000)
    parser.add_argument("--max-tokens", type=int, default=8000)
    parser.add_argument("--max-chunks", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    chunks = chunk_source(
        args.source,
        args.db,
        args.chunks_dir,
        book=args.book,
        book_order=args.book_order,
        prefix=args.prefix,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        max_chunks=args.max_chunks,
        dry_run=args.dry_run,
    )
    total_tokens = sum(c.token_count for c in chunks)
    print(f"chunks: {len(chunks)}")
    print(f"tokens: {total_tokens}")
    if chunks:
        print(f"first: lines {chunks[0].start_line}-{chunks[0].end_line}, tokens {chunks[0].token_count}, chapter={chunks[0].chapter}")
        print(f"last: lines {chunks[-1].start_line}-{chunks[-1].end_line}, tokens {chunks[-1].token_count}, chapter={chunks[-1].chapter}")
    if args.dry_run:
        print("dry_run: no chunk files or DB rows written")


if __name__ == "__main__":
    main()

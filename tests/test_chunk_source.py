from pathlib import Path
import sqlite3
import tempfile
import unittest

from scripts.chunk_source import Chunk, iter_chunks, init_chunk_tables, persist_chunk


class ChunkSourceTests(unittest.TestCase):
    def test_iter_chunks_prefers_blank_line_boundary_after_min_tokens(self):
        lines = [
            "alpha beta gamma\n",
            "delta epsilon zeta\n",
            "\n",
            "eta theta iota\n",
        ]

        chunks = list(iter_chunks(lines, source_file="sample.txt", min_tokens=5, max_tokens=20))

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].start_line, 1)
        self.assertEqual(chunks[0].end_line, 3)
        self.assertEqual(chunks[0].text, "alpha beta gamma\ndelta epsilon zeta\n\n")
        self.assertEqual(chunks[1].start_line, 4)
        self.assertEqual(chunks[1].end_line, 4)

    def test_iter_chunks_splits_before_chapter_heading_after_min_tokens(self):
        lines = [
            "one two three\n",
            "four five six\n",
            "CHAPTER TWO\n",
            "seven eight nine\n",
        ]

        chunks = list(iter_chunks(lines, source_file="sample.txt", min_tokens=5, max_tokens=20))

        self.assertEqual([c.start_line for c in chunks], [1, 3])
        self.assertEqual([c.end_line for c in chunks], [2, 4])
        self.assertEqual(chunks[1].chapter, "CHAPTER TWO")

    def test_iter_chunks_recognizes_multiword_and_soft_hyphen_chapter_headings(self):
        lines = [
            "one two three\n",
            "four five six\n",
            "CHAPTER TWENTY\u00adONE\n",
            "seven eight nine\n",
        ]

        chunks = list(iter_chunks(lines, source_file="sample.txt", min_tokens=5, max_tokens=20))

        self.assertEqual([c.start_line for c in chunks], [1, 3])
        self.assertEqual(chunks[1].chapter, "CHAPTER TWENTY\u00adONE")

    def test_iter_chunks_forces_split_at_paragraph_when_max_tokens_reached(self):
        lines = [
            "one two three four\n",
            "five six seven eight\n",
            "nine ten eleven twelve\n",
        ]

        chunks = list(iter_chunks(lines, source_file="sample.txt", min_tokens=50, max_tokens=8))

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].start_line, 1)
        self.assertEqual(chunks[0].end_line, 2)
        self.assertGreaterEqual(chunks[0].token_count, 8)
        self.assertEqual(chunks[1].start_line, 3)

    def test_persist_chunk_records_index_and_writes_chunk_file(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            db_path = tmp_path / "test.sqlite"
            chunks_dir = tmp_path / "chunks"
            conn = sqlite3.connect(db_path)
            init_chunk_tables(conn)
            chunk = Chunk(
                source_file="sample.txt",
                book="Example Book",
                book_order=1,
                start_line=10,
                end_line=12,
                start_char=100,
                end_char=180,
                token_count=13,
                chapter="CHAPTER ONE",
                text="hello world\n",
            )

            chunk_id = persist_chunk(conn, chunk, chunks_dir)

            row = conn.execute(
                "SELECT source_file, book, book_order, start_line, end_line, token_count, chapter, status "
                "FROM chunk_index WHERE chunk_id=?",
                (chunk_id,),
            ).fetchone()
            self.assertEqual(row, ("sample.txt", "Example Book", 1, 10, 12, 13, "CHAPTER ONE", "pending"))
            written = chunks_dir / "chunk_000001.txt"
            self.assertEqual(written.read_text(encoding="utf-8"), "hello world\n")
            conn.close()


if __name__ == "__main__":
    unittest.main()

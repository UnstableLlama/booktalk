import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from scripts.process_chunks import (
    CannedBackend,
    ProcessConfig,
    apply_world_extraction,
    build_known_entities,
    load_prompt_templates,
    process_one_chunk,
    finalize_artifacts,
)


SCHEMA = """
CREATE TABLE characters (id TEXT PRIMARY KEY, display_name TEXT, reviewed INTEGER DEFAULT 1);
CREATE TABLE locations (id TEXT PRIMARY KEY, display_name TEXT, reviewed INTEGER DEFAULT 1);
CREATE TABLE factions (id TEXT PRIMARY KEY, display_name TEXT, reviewed INTEGER DEFAULT 1);
CREATE TABLE items (id TEXT PRIMARY KEY, display_name TEXT, reviewed INTEGER DEFAULT 1);
CREATE TABLE events (id TEXT PRIMARY KEY, display_name TEXT, reviewed INTEGER DEFAULT 1);
CREATE TABLE generation_log (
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
);
CREATE TABLE chunk_index (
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
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE raw_extractions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id INTEGER REFERENCES chunk_index(chunk_id),
    extraction_type TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    parsed_ok INTEGER DEFAULT 0,
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


class ProcessChunksTests(unittest.TestCase):
    def test_build_known_entities_uses_only_reviewed_rows(self):
        conn = sqlite3.connect(":memory:")
        conn.executescript(SCHEMA)
        conn.execute("INSERT INTO characters VALUES ('mara_voss', 'Mara Voss', 1)")
        conn.execute("INSERT INTO characters VALUES ('bad_hallucination', 'Bad Hallucination', 0)")
        conn.execute("INSERT INTO locations VALUES ('harbor_town', 'Harbor Town', 1)")

        known = build_known_entities(conn)

        self.assertEqual(known["characters"], ["Mara Voss"])
        self.assertEqual(known["locations"], ["Harbor Town"])

    def test_process_one_chunk_writes_outputs_and_marks_completed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            chunks_dir = root / "chunks"
            intermediates_dir = root / "intermediates"
            output_dir = root / "output"
            prompts_dir = root / "prompts"
            for d in [chunks_dir, intermediates_dir, output_dir, prompts_dir]:
                d.mkdir(parents=True)
            for name in load_prompt_templates().keys():
                (prompts_dir / f"{name}.md").write_text("{passage}\n{known_entities_json}\n", encoding="utf-8")

            chunk_file = chunks_dir / "chunk_000001.txt"
            chunk_file.write_text("Mara watches smoke over Harbor Town.\n", encoding="utf-8")

            conn = sqlite3.connect(root / "test.sqlite")
            conn.executescript(SCHEMA)
            conn.execute("INSERT INTO characters VALUES ('mara_voss', 'Mara Voss', 1)")
            conn.execute("INSERT INTO locations VALUES ('harbor_town', 'Harbor Town', 1)")
            conn.execute(
                "INSERT INTO chunk_index (chunk_id, source_file, book, book_order, start_line, end_line, token_count, chapter, status) "
                "VALUES (1, 'sample.txt', 'Example Book', 1, 1, 2, 8, 'PROLOGUE', 'pending')"
            )
            conn.commit()

            backend = CannedBackend({
                "emotion": "UNEASE: Smoke changes the shape of the day.",
                "features": "- **Initiating Event**: Smoke rises over a city.",
                "world_extraction": "[]",
                "archetype": "ARCHETYPE: The Witness\nDYNAMIC: A young observer sees power at work.",
                "casting": '{"characters": ["mara_voss"], "locations": ["harbor_town"]}',
                "scene_brief": "A young observer watches violence from above.",
                "dialogue": 'Mara Voss: "Is it true?"',
                "formatting": json.dumps({
                    "messages": [{"role": "assistant", "content": "Mara Voss: \\\"Is it true?\\\""}],
                    "metadata": {"source_chunk_index": 1, "characters": ["mara_voss"]},
                }),
            })
            config = ProcessConfig(
                root=root,
                chunks_dir=chunks_dir,
                intermediates_dir=intermediates_dir,
                output_path=output_dir / "training.jsonl",
                prompts_dir=prompts_dir,
                backend=backend,
            )

            result = process_one_chunk(conn, 1, config)

            self.assertEqual(result.status, "completed")
            self.assertTrue((intermediates_dir / "chunk_000001" / "emotion.txt").exists())
            self.assertIn("Mara watches", (intermediates_dir / "chunk_000001" / "prompts" / "emotion.md").read_text(encoding="utf-8"))
            row = conn.execute("SELECT status, generation_log_chunk_index FROM chunk_index WHERE chunk_id=1").fetchone()
            self.assertEqual(row, ("completed", 1))
            log = conn.execute("SELECT emotion, archetype, characters_used, status FROM generation_log WHERE chunk_index=1").fetchone()
            self.assertEqual(log[0], "UNEASE")
            self.assertEqual(log[1], "The Witness")
            self.assertEqual(json.loads(log[2]), ["mara_voss"])
            self.assertEqual(log[3], "generated")
            self.assertEqual(len(config.output_path.read_text(encoding="utf-8").splitlines()), 1)
            raw_count = conn.execute("SELECT count(*) FROM raw_extractions WHERE chunk_id=1").fetchone()[0]
            self.assertEqual(raw_count, 8)
            conn.close()

    def test_prepare_pending_prompt_packs_respects_limit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            chunks_dir = root / "chunks"
            intermediates_dir = root / "intermediates"
            prompts_dir = root / "prompts"
            for d in [chunks_dir, intermediates_dir, prompts_dir]:
                d.mkdir(parents=True)
            for name in load_prompt_templates().keys():
                (prompts_dir / f"{name}.md").write_text("STEP {chunk_id}: {passage}", encoding="utf-8")
            for chunk_id in [1, 2, 3]:
                (chunks_dir / f"chunk_{chunk_id:06d}.txt").write_text(f"chunk {chunk_id} text", encoding="utf-8")

            conn = sqlite3.connect(root / "test.sqlite")
            conn.executescript(SCHEMA)
            for chunk_id in [1, 2, 3]:
                conn.execute(
                    "INSERT INTO chunk_index (chunk_id, source_file, book, book_order, start_line, end_line, token_count, chapter, status) "
                    "VALUES (?, 'sample.txt', 'Example Book', 1, ?, ?, 3, 'PROLOGUE', 'pending')",
                    (chunk_id, chunk_id, chunk_id),
                )
            conn.commit()
            config = ProcessConfig(
                root=root,
                chunks_dir=chunks_dir,
                intermediates_dir=intermediates_dir,
                output_path=root / "out.jsonl",
                prompts_dir=prompts_dir,
            )

            from scripts.process_chunks import prepare_pending_prompt_packs
            results = prepare_pending_prompt_packs(conn, config, limit=2)

            self.assertEqual([r.chunk_id for r in results], [1, 2])
            self.assertTrue((intermediates_dir / "chunk_000001" / "prompts" / "emotion.md").exists())
            self.assertTrue((intermediates_dir / "chunk_000002" / "prompts" / "emotion.md").exists())
            self.assertFalse((intermediates_dir / "chunk_000003").exists())
            statuses = conn.execute("SELECT status, count(*) FROM chunk_index GROUP BY status").fetchall()
            self.assertEqual(statuses, [("pending", 3)])
            conn.close()

    def test_finalize_artifacts_marks_self_generated_outputs_completed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            chunks_dir = root / "chunks"
            intermediates_dir = root / "intermediates"
            output_dir = root / "output"
            for d in [chunks_dir, intermediates_dir, output_dir]:
                d.mkdir(parents=True)
            chunk_file = chunks_dir / "chunk_000001.txt"
            chunk_file.write_text("Mara watches smoke over Harbor Town.\n", encoding="utf-8")
            artifact_dir = intermediates_dir / "chunk_000001"
            artifact_dir.mkdir()
            outputs = {
                "emotion": "UNEASE: Smoke changes the shape of the day.",
                "features": "- **Initiating Event**: Smoke rises over a city.",
                "world_extraction": "[]",
                "archetype": "ARCHETYPE: The Witness\nDYNAMIC: A young observer sees power at work.",
                "casting": '{"characters": ["mara_voss"], "locations": ["harbor_town"]}',
                "scene_brief": "A young observer watches violence from above.",
                "dialogue": 'Mara Voss: "Is it true?"',
                "formatting": json.dumps({
                    "messages": [{"role": "assistant", "content": "Mara Voss: \\\"Is it true?\\\""}],
                    "metadata": {"source_chunk_index": 1, "characters": ["mara_voss"]},
                }),
            }
            for step, text in outputs.items():
                (artifact_dir / f"{step}.txt").write_text(text, encoding="utf-8")

            conn = sqlite3.connect(root / "test.sqlite")
            conn.executescript(SCHEMA)
            conn.execute("INSERT INTO characters VALUES ('mara_voss', 'Mara Voss', 1)")
            conn.execute("INSERT INTO locations VALUES ('harbor_town', 'Harbor Town', 1)")
            conn.execute(
                "INSERT INTO chunk_index (chunk_id, source_file, book, book_order, start_line, end_line, token_count, chapter, status) "
                "VALUES (1, 'sample.txt', 'Example Book', 1, 1, 2, 8, 'PROLOGUE', 'pending')"
            )
            conn.commit()
            config = ProcessConfig(
                root=root,
                chunks_dir=chunks_dir,
                intermediates_dir=intermediates_dir,
                output_path=output_dir / "training.jsonl",
                prompts_dir=root / "prompts",
            )

            result = finalize_artifacts(conn, 1, config)

            self.assertEqual(result.status, "completed")
            self.assertEqual(conn.execute("SELECT status FROM chunk_index WHERE chunk_id=1").fetchone()[0], "completed")
            self.assertEqual(conn.execute("SELECT count(*) FROM raw_extractions WHERE chunk_id=1").fetchone()[0], 8)
            self.assertEqual(conn.execute("SELECT emotion FROM generation_log WHERE chunk_index=1").fetchone()[0], "UNEASE")
            self.assertEqual(len(config.output_path.read_text(encoding="utf-8").splitlines()), 1)
            conn.close()

    def test_apply_world_extraction_persists_entities_in_dependency_order(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "test.sqlite"
            schema = (Path(__file__).resolve().parents[1] / "schema" / "schema.sql").read_text(encoding="utf-8")
            conn = sqlite3.connect(db)
            conn.executescript(schema)
            extraction = json.dumps([
                {"table": "characters", "action": "insert", "data": {
                    "id": "mara_voss",
                    "display_name": "Mara Voss",
                    "source": "extraction",
                    "source_chunk_index": 1,
                    "reviewed": 0,
                }},
                {"table": "locations", "action": "insert", "data": {
                    "id": "the_keep",
                    "display_name": "The Keep",
                    "source": "extraction",
                    "source_chunk_index": 1,
                    "reviewed": 0,
                }},
                {"table": "factions", "action": "insert", "data": {
                    "id": "the_watch",
                    "display_name": "The Watch",
                    "source": "extraction",
                    "source_chunk_index": 1,
                    "reviewed": 0,
                }},
                {"table": "character_arcs", "action": "insert", "data": {
                    "character_id": "mara_voss",
                    "book": "Example Book",
                    "book_order": 1,
                    "chapter_range": "Prologue I",
                    "location_id": "the_keep",
                    "faction_id": "the_watch",
                    "source": "extraction",
                    "source_chunk_index": 1,
                    "reviewed": 0,
                }},
            ])

            counts, entities = apply_world_extraction(conn, extraction)

            self.assertEqual(counts["locations"], 1)
            self.assertEqual(counts["factions"], 1)
            self.assertEqual(counts["characters"], 1)
            self.assertEqual(counts["character_arcs"], 1)
            self.assertIn("characters:mara_voss", entities)
            self.assertEqual(conn.execute("SELECT count(*) FROM character_arcs").fetchone()[0], 1)
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
            conn.close()


if __name__ == "__main__":
    unittest.main()

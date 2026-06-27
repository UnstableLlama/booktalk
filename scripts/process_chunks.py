#!/usr/bin/env python3
"""Process pending booktalk chunks through the staged RP-data pipeline.

The generation backend is intentionally pluggable (bring your own model). The
script can always prepare exact prompt packs for each pending chunk; you then
have any LLM produce the per-step outputs and finalize them. Tests use a canned
backend to verify the persistence path without fabricating real dataset content.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

try:
    from scripts.load_seed import TABLE_ORDER, load_seed
except ImportError:  # pragma: no cover - direct script execution from scripts/
    from load_seed import TABLE_ORDER, load_seed

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "booktalk.sqlite"
DEFAULT_CHUNKS_DIR = ROOT / "chunks"
DEFAULT_INTERMEDIATES_DIR = ROOT / "intermediates"
DEFAULT_PROMPTS_DIR = ROOT / "prompts"
DEFAULT_OUTPUT = ROOT / "output" / "training.jsonl"
DEFAULT_PREFIX = "chunk"

STEP_ORDER = [
    "emotion",
    "features",
    "world_extraction",
    "archetype",
    "casting",
    "scene_brief",
    "dialogue",
    "formatting",
]

DEFAULT_TEMPLATES: dict[str, str] = {
    "emotion": """You are extracting the primary emotional tone of a narrative passage.\n\nConstraints:\n- Describe the emotion as experienced by characters inside the world, not by someone analyzing fiction.\n- Do not use the word reader.\n- Single paragraph, no newlines.\n- 4-5 detailed sentences.\n- Begin with EMOTION_NAME in all caps followed by a colon.\n\nPASSAGE:\n{passage}\n""",
    "features": """Extract reusable roleplay tags from this narrative passage.\n\nOutput a bulleted list with these categories: Initiating Event, Feelings, Physical Traits, Character Traits, Physical Props, Overall Setting, Settings, Genre Tags. Keep genre tags to 10 maximum. Generalize tags for reuse without copying source phrasing.\n\nPASSAGE:\n{passage}\n""",
    "world_extraction": """You are an expert lore analyst for the source work. Extract only NEW or UPDATED world-building information explicitly stated or strongly implied by the passage.\n\nOutput valid JSON array. Empty array [] if nothing new should be extracted. For new characters create both characters and character_arcs rows. For temporal tables include book and book_order. Use only THIS passage; do not infer from general knowledge of the work.\n\nRelationship sweep (mandatory): before returning, deliberately scan for relationships between characters and emit a character_relationships row for each, including ones clearly implied by behavior. Relationships are the most commonly missed extraction. Sweep at least these dimensions (non-exhaustive, adapt to genre): patron/agent or handler/operative; superior/subordinate; friendship; co-conspirator/ally; political alliance; romantic or sexual; former spouse/lovers; vendetta/enmity/rivalry; infatuation/unrequited; protector/protected; factional or guild tension. For each relationship: create entries in BOTH directions, put the category in relationship_type and specifics in description, and include book and book_order.\n\nKNOWN ENTITIES:\n{known_entities_json}\n\nPASSAGE:\n{passage}\n""",
    "archetype": """Identify the primary narrative archetype in this passage's emotional context.\n\nOutput format:\nARCHETYPE: [name]\nDYNAMIC: [2-3 sentences describing the archetypal dynamic without summarizing plot]\n\nEMOTION:\n{emotion}\n\nPASSAGE:\n{passage}\n""",
    "casting": """Select up to four characters for the generated RP scene using the passage and reviewed World DB entities. Prefer canon matches from known entities. Do not invent unless the passage truly lacks usable canon characters.\n\nOutput JSON object: {\"characters\": [ids], \"locations\": [ids], \"notes\": \"...\"}\n\nKNOWN ENTITIES:\n{known_entities_json}\n\nEMOTION:\n{emotion}\n\nFEATURES:\n{features}\n\nARCHETYPE:\n{archetype}\n\nPASSAGE:\n{passage}\n""",
    "scene_brief": """Write ~200 words of director's notes for an original RP scene grounded in the passage. No dialogue. Establish setting, positions, emotional stakes, and central tension. Do not copy or closely paraphrase source prose.\n\nCASTING:\n{casting}\n\nEMOTION:\n{emotion}\n\nFEATURES:\n{features}\n\nARCHETYPE:\n{archetype}\n\nPASSAGE:\n{passage}\n""",
    "dialogue": """Generate the roleplay scene using name-prefixed dialogue lines.\n\nConstraints:\n- Use Character: \"Dialogue\" format.\n- No asterisks, markdown headers, or emoji.\n- Distinct character voices.\n- Use source only for grounding canon facts and emotional stakes; do not quote or closely paraphrase source prose.\n\nSCENE BRIEF:\n{scene_brief}\n\nCASTING:\n{casting}\n""",
    "formatting": """Format the generated dialogue as one JSON object suitable for JSONL training data.\n\nSchema:\n{\n  \"messages\": [\n    {\"role\": \"system\", \"content\": \"...\"},\n    {\"role\": \"user\", \"content\": \"...\"},\n    {\"role\": \"assistant\", \"content\": \"...\"}\n  ],\n  \"metadata\": {\n    \"source_chunk_index\": {chunk_id},\n    \"emotion\": \"...\",\n    \"archetype\": \"...\",\n    \"characters\": [...],\n    \"genre_tags\": [...],\n    \"generation_model\": \"...\",\n    \"pipeline_version\": \"0.1\"\n  }\n}\n\nDIALOGUE:\n{dialogue}\n\nCASTING:\n{casting}\n\nEMOTION:\n{emotion}\n\nARCHETYPE:\n{archetype}\n""",
}


class Backend(Protocol):
    def generate(self, step: str, prompt: str) -> str:
        ...


class CannedBackend:
    def __init__(self, outputs: dict[str, str]):
        self.outputs = outputs

    def generate(self, step: str, prompt: str) -> str:
        if step not in self.outputs:
            raise KeyError(f"No canned output for step {step}")
        return self.outputs[step]


@dataclass
class ProcessConfig:
    root: Path = ROOT
    chunks_dir: Path = DEFAULT_CHUNKS_DIR
    intermediates_dir: Path = DEFAULT_INTERMEDIATES_DIR
    output_path: Path = DEFAULT_OUTPUT
    prompts_dir: Path = DEFAULT_PROMPTS_DIR
    prefix: str = DEFAULT_PREFIX
    backend: Backend | None = None
    pipeline_version: str = "0.1"


@dataclass
class ProcessResult:
    chunk_id: int
    status: str
    artifact_dir: Path
    output_path: Path | None = None


def load_prompt_templates(prompts_dir: Path | None = None) -> dict[str, str]:
    templates = dict(DEFAULT_TEMPLATES)
    if prompts_dir and prompts_dir.exists():
        for step in STEP_ORDER:
            path = prompts_dir / f"{step}.md"
            if path.exists():
                templates[step] = path.read_text(encoding="utf-8")
    return templates


def write_default_prompt_templates(prompts_dir: Path = DEFAULT_PROMPTS_DIR) -> None:
    prompts_dir.mkdir(parents=True, exist_ok=True)
    for step, template in DEFAULT_TEMPLATES.items():
        path = prompts_dir / f"{step}.md"
        if not path.exists():
            path.write_text(template, encoding="utf-8")


def build_known_entities(conn: sqlite3.Connection) -> dict[str, list[str]]:
    mapping = {
        "characters": "characters",
        "locations": "locations",
        "factions": "factions",
        "items": "items",
        "events": "events",
    }
    out: dict[str, list[str]] = {}
    for key, table in mapping.items():
        rows = conn.execute(
            f"SELECT display_name FROM {table} WHERE COALESCE(reviewed, 0)=1 ORDER BY display_name"
        ).fetchall()
        out[key] = [r[0] for r in rows]
    return out


def get_chunk_row(conn: sqlite3.Connection, chunk_id: int) -> dict[str, object]:
    cur = conn.execute("SELECT * FROM chunk_index WHERE chunk_id=?", (chunk_id,))
    row = cur.fetchone()
    if row is None:
        raise ValueError(f"No chunk_index row for chunk_id={chunk_id}")
    columns = [desc[0] for desc in cur.description]
    return dict(zip(columns, row))


def next_pending_chunk_id(conn: sqlite3.Connection) -> int | None:
    row = conn.execute("SELECT chunk_id FROM chunk_index WHERE status='pending' ORDER BY chunk_id LIMIT 1").fetchone()
    return int(row[0]) if row else None


def chunk_file_path(chunks_dir: Path, chunk_id: int, prefix: str = DEFAULT_PREFIX) -> Path:
    return chunks_dir / f"{prefix}_{chunk_id:06d}.txt"


def artifact_dir(intermediates_dir: Path, chunk_id: int, prefix: str = DEFAULT_PREFIX) -> Path:
    return intermediates_dir / f"{prefix}_{chunk_id:06d}"


def render_prompt(template: str, context: dict[str, str | int]) -> str:
    rendered = template
    for key, value in context.items():
        rendered = rendered.replace("{" + key + "}", str(value))
    return rendered


def parse_emotion_name(text: str) -> str:
    match = re.match(r"\s*([A-Z][A-Z _-]{1,80})\s*:", text)
    return match.group(1).strip().replace(" ", "_") if match else "UNKNOWN"


def parse_archetype_name(text: str) -> str:
    match = re.search(r"ARCHETYPE:\s*(.+)", text, re.IGNORECASE)
    return match.group(1).strip() if match else "UNKNOWN"


def parse_casting(text: str) -> tuple[list[str], list[str]]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [], []
    characters = data.get("characters", []) if isinstance(data, dict) else []
    locations = data.get("locations", []) if isinstance(data, dict) else []
    return list(characters) if isinstance(characters, list) else [], list(locations) if isinstance(locations, list) else []


def validate_jsonl_object(text: str) -> dict:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("formatted output must be a JSON object")
    if "messages" not in data or "metadata" not in data:
        raise ValueError("formatted output must contain messages and metadata")
    return data


def parse_world_extraction(text: str) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """Convert staged world_extraction JSON array into load_seed table rows.

    Expected artifact shape is a list of objects with table/action/data. Actions
    are currently insert/update; load_seed handles both idempotently via upsert.
    """
    payload = json.loads(text)
    if not isinstance(payload, list):
        raise ValueError("world_extraction output must be a JSON array")
    grouped: dict[str, list[dict[str, Any]]] = {table: [] for table in TABLE_ORDER}
    created: list[str] = []
    for i, entry in enumerate(payload):
        if not isinstance(entry, dict):
            raise ValueError(f"world_extraction[{i}] must be an object")
        table = entry.get("table")
        action = entry.get("action")
        data = entry.get("data")
        if table not in TABLE_ORDER:
            raise ValueError(f"world_extraction[{i}] unsupported table: {table!r}")
        if action not in {"insert", "update"}:
            raise ValueError(f"world_extraction[{i}] unsupported action: {action!r}")
        if not isinstance(data, dict):
            raise ValueError(f"world_extraction[{i}].data must be an object")
        grouped[table].append(data)
        identifier = data.get("id") or data.get("character_id") or data.get("event_id")
        if isinstance(identifier, str):
            created.append(f"{table}:{identifier}")
    return {table: rows for table, rows in grouped.items() if rows}, created


def apply_world_extraction(conn: sqlite3.Connection, text: str, dry_run: bool = False) -> tuple[dict[str, int], list[str]]:
    seed, created = parse_world_extraction(text)
    if not seed:
        return {}, []
    counts = load_seed(conn, seed, dry_run=dry_run)
    return counts, created


def insert_raw(conn: sqlite3.Connection, chunk_id: int, step: str, raw: str, parsed_ok: bool = True, error: str | None = None) -> None:
    conn.execute(
        "INSERT INTO raw_extractions (chunk_id, extraction_type, raw_json, parsed_ok, error) VALUES (?, ?, ?, ?, ?)",
        (chunk_id, step, raw, 1 if parsed_ok else 0, error),
    )


def prepare_pending_prompt_packs(conn: sqlite3.Connection, config: ProcessConfig, limit: int = 1) -> list[ProcessResult]:
    rows = conn.execute(
        "SELECT chunk_id FROM chunk_index WHERE status='pending' ORDER BY chunk_id LIMIT ?",
        (limit,),
    ).fetchall()
    return [prepare_prompt_pack(conn, int(row[0]), config) for row in rows]


def prepare_prompt_pack(conn: sqlite3.Connection, chunk_id: int, config: ProcessConfig) -> ProcessResult:
    row = get_chunk_row(conn, chunk_id)
    chunk_path = chunk_file_path(config.chunks_dir, chunk_id, config.prefix)
    passage = chunk_path.read_text(encoding="utf-8")
    known_entities_json = json.dumps(build_known_entities(conn), ensure_ascii=False, indent=2)
    templates = load_prompt_templates(config.prompts_dir)
    out_dir = artifact_dir(config.intermediates_dir, chunk_id, config.prefix)
    prompts_out = out_dir / "prompts"
    prompts_out.mkdir(parents=True, exist_ok=True)
    context: dict[str, str | int] = {
        "chunk_id": chunk_id,
        "passage": passage,
        "known_entities_json": known_entities_json,
        "book": row["book"] or "Unknown",
        "book_order": row["book_order"] or 1,
        "chapter": row["chapter"] or "",
    }
    for step in STEP_ORDER:
        prompt = render_prompt(templates[step], context)
        (prompts_out / f"{step}.md").write_text(prompt, encoding="utf-8")
        # Downstream prompts are still useful as skeletons before outputs exist.
        context.setdefault(step, "")
    return ProcessResult(chunk_id=chunk_id, status="prepared", artifact_dir=out_dir)


def _record_outputs(conn: sqlite3.Connection, chunk_id: int, config: ProcessConfig, outputs: dict[str, str]) -> ProcessResult:
    row = get_chunk_row(conn, chunk_id)
    out_dir = artifact_dir(config.intermediates_dir, chunk_id, config.prefix)
    try:
        missing = [step for step in STEP_ORDER if step not in outputs or not outputs[step].strip()]
        if missing:
            raise ValueError(f"Missing required artifact outputs for chunk {chunk_id}: {missing}")

        conn.execute("DELETE FROM raw_extractions WHERE chunk_id=?", (chunk_id,))
        for step in STEP_ORDER:
            output = outputs[step]
            parsed_ok = True
            error = None
            if step in {"world_extraction", "casting", "formatting"}:
                try:
                    json.loads(output)
                except json.JSONDecodeError as exc:
                    parsed_ok = False
                    error = str(exc)
            insert_raw(conn, chunk_id, step, output, parsed_ok=parsed_ok, error=error)

        formatted = validate_jsonl_object(outputs["formatting"])
        world_counts, world_entities = apply_world_extraction(conn, outputs["world_extraction"])
        config.output_path.parent.mkdir(parents=True, exist_ok=True)
        with config.output_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(formatted, ensure_ascii=False) + "\n")

        characters_used, locations_used = parse_casting(outputs.get("casting", "{}"))
        emotion = parse_emotion_name(outputs.get("emotion", ""))
        archetype = parse_archetype_name(outputs.get("archetype", ""))
        conn.execute(
            """
            INSERT INTO generation_log
            (chunk_index, source_file, book, book_order, emotion, archetype,
             characters_used, locations_referenced, new_entities_created,
             training_example_id, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'generated')
            ON CONFLICT(chunk_index) DO UPDATE SET
              emotion=excluded.emotion,
              archetype=excluded.archetype,
              characters_used=excluded.characters_used,
              locations_referenced=excluded.locations_referenced,
              new_entities_created=excluded.new_entities_created,
              training_example_id=excluded.training_example_id,
              status=excluded.status
            """,
            (
                chunk_id,
                row["source_file"],
                row["book"],
                row["book_order"],
                emotion,
                archetype,
                json.dumps(characters_used, ensure_ascii=False),
                json.dumps(locations_used, ensure_ascii=False),
                json.dumps(world_entities, ensure_ascii=False),
                f"{config.prefix}_{chunk_id:06d}",
            ),
        )
        conn.execute(
            "UPDATE chunk_index SET status='completed', processed_at=CURRENT_TIMESTAMP, generation_log_chunk_index=? WHERE chunk_id=?",
            (chunk_id, chunk_id),
        )
        conn.commit()
        return ProcessResult(chunk_id=chunk_id, status="completed", artifact_dir=out_dir, output_path=config.output_path)
    except Exception as exc:
        conn.execute("UPDATE chunk_index SET status='failed' WHERE chunk_id=?", (chunk_id,))
        conn.commit()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "error.txt").write_text(str(exc), encoding="utf-8")
        raise


def finalize_artifacts(conn: sqlite3.Connection, chunk_id: int, config: ProcessConfig) -> ProcessResult:
    """Finalize self-generated step output files for a chunk.

    Expected files live under intermediates/<prefix>_XXXXXX/{step}.txt for each
    step in STEP_ORDER. This is the normal path when an LLM you supply is the
    generation backend: prepare prompts, generate/write outputs as files, then
    run this finalizer to validate/persist them.
    """
    out_dir = artifact_dir(config.intermediates_dir, chunk_id, config.prefix)
    outputs: dict[str, str] = {}
    missing: list[str] = []
    for step in STEP_ORDER:
        path = out_dir / f"{step}.txt"
        if not path.exists():
            missing.append(str(path))
        else:
            outputs[step] = path.read_text(encoding="utf-8")
    if missing:
        raise FileNotFoundError("Missing artifact files:\n" + "\n".join(missing))
    return _record_outputs(conn, chunk_id, config, outputs)


def process_one_chunk(conn: sqlite3.Connection, chunk_id: int, config: ProcessConfig) -> ProcessResult:
    if config.backend is None:
        raise ValueError("process_one_chunk requires a generation backend; use prepare_prompt_pack for prompt-only mode")
    row = get_chunk_row(conn, chunk_id)
    chunk_path = chunk_file_path(config.chunks_dir, chunk_id, config.prefix)
    passage = chunk_path.read_text(encoding="utf-8")
    known_entities_json = json.dumps(build_known_entities(conn), ensure_ascii=False, indent=2)
    templates = load_prompt_templates(config.prompts_dir)
    out_dir = artifact_dir(config.intermediates_dir, chunk_id, config.prefix)
    prompts_out = out_dir / "prompts"
    prompts_out.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    conn.execute("UPDATE chunk_index SET status='processing' WHERE chunk_id=?", (chunk_id,))
    conn.commit()

    context: dict[str, str | int] = {
        "chunk_id": chunk_id,
        "passage": passage,
        "known_entities_json": known_entities_json,
        "book": row["book"] or "Unknown",
        "book_order": row["book_order"] or 1,
        "chapter": row["chapter"] or "",
    }
    outputs: dict[str, str] = {}
    for step in STEP_ORDER:
        prompt = render_prompt(templates[step], context)
        (prompts_out / f"{step}.md").write_text(prompt, encoding="utf-8")
        output = config.backend.generate(step, prompt)
        outputs[step] = output
        context[step] = output
        (out_dir / f"{step}.txt").write_text(output, encoding="utf-8")
    return _record_outputs(conn, chunk_id, config, outputs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS_DIR)
    parser.add_argument("--intermediates-dir", type=Path, default=DEFAULT_INTERMEDIATES_DIR)
    parser.add_argument("--prompts-dir", type=Path, default=DEFAULT_PROMPTS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX, help="Filename prefix for chunk/intermediate files (must match chunk_source.py)")
    parser.add_argument("--chunk-id", type=int)
    parser.add_argument("--next", action="store_true", help="Use next pending chunk")
    parser.add_argument("--prepare-only", action="store_true", help="Write prompt pack only; do not call a model or change chunk status")
    parser.add_argument("--limit", type=int, default=1, help="Number of pending chunks to prepare when using --next --prepare-only")
    parser.add_argument("--finalize-artifacts", action="store_true", help="Validate/persist self-generated step .txt artifacts for a chunk")
    parser.add_argument("--write-default-prompts", action="store_true")
    args = parser.parse_args()

    if args.write_default_prompts:
        write_default_prompt_templates(args.prompts_dir)
        print(f"wrote prompt templates to {args.prompts_dir}")

    conn = sqlite3.connect(args.db)
    try:
        chunk_id = args.chunk_id
        if args.next or chunk_id is None:
            chunk_id = next_pending_chunk_id(conn)
        if chunk_id is None:
            print("no pending chunk found")
            return
        config = ProcessConfig(
            chunks_dir=args.chunks_dir,
            intermediates_dir=args.intermediates_dir,
            output_path=args.output,
            prompts_dir=args.prompts_dir,
            prefix=args.prefix,
        )
        if args.prepare_only:
            if args.next and args.chunk_id is None:
                results = prepare_pending_prompt_packs(conn, config, limit=args.limit)
                for result in results:
                    print(f"prepared chunk {result.chunk_id}: {result.artifact_dir}")
                print(f"prepared_count: {len(results)}")
                return
            result = prepare_prompt_pack(conn, chunk_id, config)
            print(f"prepared chunk {result.chunk_id}: {result.artifact_dir}")
            return
        if args.finalize_artifacts:
            result = finalize_artifacts(conn, chunk_id, config)
            print(f"finalized chunk {result.chunk_id}: {result.output_path}")
            return
        raise SystemExit("No live generation backend is configured. Use --prepare-only, --finalize-artifacts, or call process_one_chunk with a backend.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()

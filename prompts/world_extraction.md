# Step 2b: World Extraction

You are an expert lore analyst for the source work. Extract only NEW or UPDATED world-building information explicitly stated or strongly implied by the passage.

Output valid JSON array. Empty array [] if nothing new should be extracted.

For each entity output:
- table
- action: insert or update
- data: fields matching the SQLite schema

Rules:
- For new characters create BOTH a `characters` row and a `character_arcs` row.
- Do not put personality or beliefs on the `characters` table; those belong in `character_arcs`.
- For existing characters, separate identity-level updates from state-level updates.
- For temporal tables include `book` and `book_order`.
- For relationships create entries in both directions.
- Do not infer from general series knowledge.

KNOWN ENTITIES:
{known_entities_json}

PASSAGE:
{passage}

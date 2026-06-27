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
- Do not infer from general knowledge of the work; use only THIS passage.

## Relationship sweep (mandatory)

Before you return, explicitly scan the passage for relationships between characters
and emit a `character_relationships` row for each one. Relationships are the most
commonly missed extraction, so do this deliberately rather than only recording the
obvious ones. Include relationships that are clearly implied by how characters
speak to or act toward one another, not just those stated outright.

Sweep for, at minimum, these relationship dimensions (non-exhaustive — adapt to the
work's genre):
- patron / agent or handler / operative
- superior / subordinate (command, employment, service)
- friendship or companionship
- co-conspirator or ally in a shared scheme
- political alliance
- romantic or sexual relationship
- former spouse / former lovers
- vendetta, enmity, or rivalry
- infatuation or unrequited attraction
- protector / protected (guardian, dependent)
- factional, guild, or group tension

For each relationship row:
- Create entries in BOTH directions (one for a -> b and one for b -> a).
- Put the category in `relationship_type` and the specifics in `description`.
- Include `book` and `book_order` (relationships are temporal).
- Record only relationships grounded in this passage.

KNOWN ENTITIES:
{known_entities_json}

PASSAGE:
{passage}

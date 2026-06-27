# Seed files

Seed files let you load **manually reviewed** canon entities (characters, locations,
factions, items, events, and their temporal arcs/relationships) into the booktalk
SQLite world database before generation begins. Seeding with a small set of
high-quality, hand-checked entities gives the pipeline reliable "known entities" to
match against, which keeps the model from inventing or misnaming canon.

A seed file is a JSON object mapping table names to arrays of row objects. See
[`seed.example.json`](seed.example.json) for the structure. Rows are inserted in
dependency order, and tables that have them default to `source='seed'` and
`reviewed=1`.

## Usage

```bash
# Validate without writing (recommended first)
python3 scripts/load_seed.py seeds/my_seed.json --dry-run

# Load for real
python3 scripts/load_seed.py seeds/my_seed.json
```

## Notes

- Rerunning a corrected seed file **updates** existing rows via update-or-insert
  semantics rather than deleting dependent rows, so you can iterate safely.
- The loader handles nullable uniqueness fields manually, so rerunning a row with,
  for example, `chapter_range: null` updates the existing arc instead of creating a
  duplicate.
- Keep `seed.example.json` as a reference; create your own reviewed seed files
  alongside it (e.g. `seeds/my_seed.json`). Your own seed files are gitignored by
  default.

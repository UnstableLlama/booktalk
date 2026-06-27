# Step 8: World DB Update

This step is executed by code after Step 2b and Step 7 outputs are parsed.

Inputs:
- world_extraction JSON array
- generated/cast character IDs
- emotion
- archetype
- chunk metadata

Operations:
- Insert/update extracted entities with `source='extracted'`, `source_chunk_index=<chunk_id>`, `reviewed=0`.
- Insert/update generation_log.
- Mark chunk_index row completed only after JSONL output and DB updates succeed.
- Leave failed chunks as `failed` with an error artifact.

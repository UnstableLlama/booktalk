# Step 7: Formatting and Output

Format the generated dialogue as one JSON object suitable for JSONL training data.

Schema:
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "metadata": {
    "source_chunk_index": {chunk_id},
    "emotion": "...",
    "archetype": "...",
    "characters": [...],
    "genre_tags": [...],
    "generation_model": "...",
    "pipeline_version": "0.1"
  }
}

Return only valid JSON. No markdown fence.

The assistant content must remain conventional prose with integrated dialogue. Do not convert it to script format. Preserve the dialogue step's deliberate uncertainty and do not add a thematic summary, explanatory coda, or second ending while formatting.

DIALOGUE:
{dialogue}

CASTING:
{casting}

EMOTION:
{emotion}

ARCHETYPE:
{archetype}

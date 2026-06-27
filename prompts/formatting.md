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

DIALOGUE:
{dialogue}

CASTING:
{casting}

EMOTION:
{emotion}

ARCHETYPE:
{archetype}

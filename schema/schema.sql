-- booktalk SQLite schema
-- Book -> roleplay dataset pipeline: canon world database + pipeline tracking.
-- Idempotent: safe to run repeatedly.

PRAGMA foreign_keys = ON;

-- ============================================================
-- CORE ENTITIES
-- ============================================================

CREATE TABLE IF NOT EXISTS characters (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    species TEXT,
    physical_base TEXT,
    core_identity TEXT,
    voice_notes TEXT,
    first_appearance TEXT,
    source TEXT DEFAULT 'seed',
    source_chunk_index INTEGER,
    reviewed INTEGER DEFAULT 0 CHECK (reviewed IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS aliases (
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    alias TEXT NOT NULL,
    context TEXT,
    PRIMARY KEY (character_id, alias)
);

CREATE TABLE IF NOT EXISTS locations (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    location_type TEXT,
    parent_location_id TEXT REFERENCES locations(id),
    description TEXT,
    cultural_notes TEXT,
    key_facts TEXT,
    source TEXT DEFAULT 'seed',
    source_chunk_index INTEGER,
    reviewed INTEGER DEFAULT 0 CHECK (reviewed IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS factions (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    faction_type TEXT,
    description TEXT,
    goals TEXT,
    key_facts TEXT,
    source TEXT DEFAULT 'seed',
    source_chunk_index INTEGER,
    reviewed INTEGER DEFAULT 0 CHECK (reviewed IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    item_type TEXT,
    description TEXT,
    powers TEXT,
    key_facts TEXT,
    source TEXT DEFAULT 'seed',
    source_chunk_index INTEGER,
    reviewed INTEGER DEFAULT 0 CHECK (reviewed IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    event_type TEXT,
    description TEXT,
    consequences TEXT,
    book TEXT,
    book_order INTEGER,
    approximate_order INTEGER,
    source TEXT DEFAULT 'seed',
    source_chunk_index INTEGER,
    reviewed INTEGER DEFAULT 0 CHECK (reviewed IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ============================================================
-- TEMPORAL CHARACTER STATE
-- ============================================================

CREATE TABLE IF NOT EXISTS character_arcs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    book TEXT NOT NULL,
    book_order INTEGER NOT NULL,
    chapter_range TEXT,
    status TEXT,
    title_or_role TEXT,
    location_id TEXT REFERENCES locations(id),
    faction_id TEXT REFERENCES factions(id),
    personality TEXT,
    physical_changes TEXT,
    key_developments TEXT,
    voice_evolution TEXT,
    beliefs TEXT,
    internal_conflict TEXT,
    source TEXT DEFAULT 'seed',
    source_chunk_index INTEGER,
    reviewed INTEGER DEFAULT 0 CHECK (reviewed IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(character_id, book, chapter_range)
);

CREATE TABLE IF NOT EXISTS character_relationships (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    character_a_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    character_b_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    relationship_type TEXT NOT NULL,
    description TEXT,
    status TEXT DEFAULT 'active',
    book TEXT,
    book_order INTEGER,
    source_chunk_index INTEGER,
    reviewed INTEGER DEFAULT 0 CHECK (reviewed IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CHECK (character_a_id <> character_b_id),
    UNIQUE(character_a_id, character_b_id, relationship_type, book)
);

CREATE TABLE IF NOT EXISTS character_factions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    faction_id TEXT NOT NULL REFERENCES factions(id) ON DELETE CASCADE,
    role TEXT,
    status TEXT DEFAULT 'active',
    book TEXT,
    book_order INTEGER,
    source_chunk_index INTEGER,
    reviewed INTEGER DEFAULT 0 CHECK (reviewed IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(character_id, faction_id, book)
);

CREATE TABLE IF NOT EXISTS character_locations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    location_id TEXT NOT NULL REFERENCES locations(id) ON DELETE CASCADE,
    association_type TEXT,
    book TEXT,
    book_order INTEGER,
    source_chunk_index INTEGER,
    reviewed INTEGER DEFAULT 0 CHECK (reviewed IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(character_id, location_id, association_type, book)
);

CREATE TABLE IF NOT EXISTS event_participants (
    event_id TEXT NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    role TEXT,
    source_chunk_index INTEGER,
    reviewed INTEGER DEFAULT 0 CHECK (reviewed IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (event_id, character_id)
);

CREATE TABLE IF NOT EXISTS event_locations (
    event_id TEXT NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    location_id TEXT NOT NULL REFERENCES locations(id) ON DELETE CASCADE,
    source_chunk_index INTEGER,
    reviewed INTEGER DEFAULT 0 CHECK (reviewed IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (event_id, location_id)
);

CREATE TABLE IF NOT EXISTS item_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    event_id TEXT REFERENCES events(id),
    relation TEXT,
    book TEXT,
    book_order INTEGER,
    source_chunk_index INTEGER,
    reviewed INTEGER DEFAULT 0 CHECK (reviewed IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(item_id, character_id, relation, book)
);

-- ============================================================
-- PIPELINE TRACKING
-- ============================================================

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
    status TEXT DEFAULT 'generated' CHECK (status IN ('generated','reviewed','approved','rejected','failed')),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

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
    status TEXT DEFAULT 'pending' CHECK (status IN ('pending','processing','completed','failed','skipped')),
    processed_at TIMESTAMP,
    generation_log_chunk_index INTEGER REFERENCES generation_log(chunk_index),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(source_file, start_line, end_line)
);

-- Preserve raw model extraction payloads for debugging/replay before normalization.
CREATE TABLE IF NOT EXISTS raw_extractions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id INTEGER REFERENCES chunk_index(chunk_id) ON DELETE CASCADE,
    extraction_type TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    parsed_ok INTEGER DEFAULT 0 CHECK (parsed_ok IN (0, 1)),
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Populate this per project, either with a seed file or with --book / --book-order
-- on chunk_source.py. For a single standalone book, one row (book_order = 1) is enough.
CREATE TABLE IF NOT EXISTS books (
    book_order INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    timeline_note TEXT
);

-- ============================================================
-- INDEXES
-- ============================================================

CREATE INDEX IF NOT EXISTS idx_characters_display_name ON characters(display_name);
CREATE INDEX IF NOT EXISTS idx_characters_reviewed ON characters(reviewed, source_chunk_index);
CREATE INDEX IF NOT EXISTS idx_aliases_alias ON aliases(alias);
CREATE INDEX IF NOT EXISTS idx_character_arcs_character_book ON character_arcs(character_id, book_order);
CREATE INDEX IF NOT EXISTS idx_character_arcs_reviewed ON character_arcs(reviewed, source_chunk_index);
CREATE INDEX IF NOT EXISTS idx_relationships_a_book ON character_relationships(character_a_id, book_order);
CREATE INDEX IF NOT EXISTS idx_relationships_b_book ON character_relationships(character_b_id, book_order);
CREATE INDEX IF NOT EXISTS idx_relationships_reviewed ON character_relationships(reviewed, source_chunk_index);
CREATE INDEX IF NOT EXISTS idx_locations_reviewed ON locations(reviewed, source_chunk_index);
CREATE INDEX IF NOT EXISTS idx_factions_reviewed ON factions(reviewed, source_chunk_index);
CREATE INDEX IF NOT EXISTS idx_items_reviewed ON items(reviewed, source_chunk_index);
CREATE INDEX IF NOT EXISTS idx_events_book_order ON events(book_order, approximate_order);
CREATE INDEX IF NOT EXISTS idx_events_reviewed ON events(reviewed, source_chunk_index);
CREATE INDEX IF NOT EXISTS idx_chunk_index_status ON chunk_index(status, chunk_id);
CREATE INDEX IF NOT EXISTS idx_chunk_index_source_lines ON chunk_index(source_file, start_line, end_line);

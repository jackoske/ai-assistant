-- Long-term memory: per-user fact knowledge base with embeddings

CREATE TABLE IF NOT EXISTS user_knowledge (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    fact TEXT NOT NULL,
    category TEXT DEFAULT 'general',
    embedding BLOB,
    confidence REAL NOT NULL DEFAULT 0.5,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_user_knowledge_user ON user_knowledge(user_id, is_active);

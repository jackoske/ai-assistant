-- Proactive monitors: URL change, RSS feeds, journal patterns

CREATE TABLE IF NOT EXISTS monitors (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    monitor_type TEXT NOT NULL CHECK (monitor_type IN ('url', 'rss', 'journal')),
    config TEXT NOT NULL DEFAULT '{}',
    check_interval_minutes INTEGER NOT NULL DEFAULT 60,
    last_state_hash TEXT DEFAULT '',
    last_checked_at TEXT,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_monitors_user ON monitors(user_id, is_active);
CREATE INDEX IF NOT EXISTS idx_monitors_active ON monitors(is_active);

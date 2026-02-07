-- Access control: allowlist of permitted users
-- Admins are defined in config, this table stores dynamically added users

CREATE TABLE IF NOT EXISTS allowed_users (
    id INTEGER PRIMARY KEY,
    telegram_id INTEGER UNIQUE NOT NULL,
    added_by INTEGER,  -- Admin telegram_id who added this user
    reason TEXT,       -- Optional note about why they were added
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (added_by) REFERENCES users(telegram_id)
);

CREATE INDEX IF NOT EXISTS idx_allowed_users_telegram ON allowed_users(telegram_id);

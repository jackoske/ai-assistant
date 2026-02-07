-- Scheduled tasks and reminders

CREATE TABLE IF NOT EXISTS scheduled_tasks (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    task_type TEXT NOT NULL CHECK (task_type IN ('reminder', 'recurring')),
    description TEXT NOT NULL,
    next_run_at TEXT NOT NULL,
    schedule_cron TEXT,
    action_type TEXT NOT NULL DEFAULT 'message',
    action_data TEXT DEFAULT '',
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_scheduled_tasks_user ON scheduled_tasks(user_id);
CREATE INDEX IF NOT EXISTS idx_scheduled_tasks_due ON scheduled_tasks(is_active, next_run_at);

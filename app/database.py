from pathlib import Path
import sqlite3

DB_PATH = Path(__file__).resolve().parent.parent / "app.db"

TEAMS = (
    ("Donanim Destek Ekibi", "Donanim"),
    ("Ag ve Altyapi Ekibi", "Ag"),
    ("Cihaz ve Yazici Destegi", "Yazdirma"),
    ("Kimlik ve Yetkilendirme Ekibi", "Erisim"),
    ("Kurumsal Yazilim Ekibi", "Yazilim"),
    ("Genel Destek Ekibi", "Diger"),
)


def connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db() -> None:
    with connect() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS teams (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                category TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('employee', 'technician', 'approver', 'admin')),
                team_id INTEGER,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY(team_id) REFERENCES teams(id)
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                impact TEXT NOT NULL,
                urgency TEXT NOT NULL,
                category TEXT,
                priority TEXT,
                team TEXT,
                assigned_team TEXT,
                assigned_to_id INTEGER,
                requester_id INTEGER,
                confidence REAL,
                status TEXT NOT NULL DEFAULT 'Yeni',
                solution TEXT,
                follow_up_question TEXT,
                resolution TEXT,
                resolved_at TEXT,
                resolved_by_id INTEGER,
                sources TEXT,
                model_name TEXT,
                llm_status TEXT,
                llm_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                llm_completion_tokens INTEGER NOT NULL DEFAULT 0,
                llm_latency_ms REAL,
                requires_approval INTEGER NOT NULL DEFAULT 0,
                sla_due_at TEXT,
                first_response_at TEXT,
                sla_warning_sent_at TEXT,
                reassignment_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY(assigned_to_id) REFERENCES users(id),
                FOREIGN KEY(requester_id) REFERENCES users(id),
                FOREIGN KEY(resolved_by_id) REFERENCES users(id)
            );
            CREATE TABLE IF NOT EXISTS approvals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id INTEGER NOT NULL,
                requester TEXT NOT NULL,
                decision TEXT,
                approver TEXT,
                approver_id INTEGER,
                comment TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                decided_at TEXT,
                FOREIGN KEY(ticket_id) REFERENCES tickets(id),
                FOREIGN KEY(approver_id) REFERENCES users(id)
            );
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                details TEXT,
                actor TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY(ticket_id) REFERENCES tickets(id)
            );
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id INTEGER NOT NULL,
                recipient TEXT NOT NULL,
                user_id INTEGER,
                message TEXT NOT NULL,
                channel TEXT NOT NULL DEFAULT 'in_app',
                status TEXT NOT NULL DEFAULT 'queued',
                sent_at TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY(ticket_id) REFERENCES tickets(id),
                FOREIGN KEY(user_id) REFERENCES users(id)
            );
            CREATE TABLE IF NOT EXISTS comments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                body TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY(ticket_id) REFERENCES tickets(id),
                FOREIGN KEY(user_id) REFERENCES users(id)
            );
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                corrected_category TEXT,
                corrected_team TEXT,
                rating INTEGER CHECK(rating BETWEEN 1 AND 5),
                comment TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                UNIQUE(ticket_id, user_id),
                FOREIGN KEY(ticket_id) REFERENCES tickets(id),
                FOREIGN KEY(user_id) REFERENCES users(id)
            );
            """
        )
        columns = {
            row["name"] for row in db.execute("PRAGMA table_info(tickets)").fetchall()
        }
        migrations = {
            "assigned_team": "TEXT",
            "assigned_to_id": "INTEGER REFERENCES users(id)",
            "requester_id": "INTEGER REFERENCES users(id)",
            "resolution": "TEXT",
            "follow_up_question": "TEXT",
            "resolved_at": "TEXT",
            "resolved_by_id": "INTEGER REFERENCES users(id)",
            "model_name": "TEXT",
            "llm_status": "TEXT",
            "llm_prompt_tokens": "INTEGER NOT NULL DEFAULT 0",
            "llm_completion_tokens": "INTEGER NOT NULL DEFAULT 0",
            "llm_latency_ms": "REAL",
            "sla_due_at": "TEXT",
            "first_response_at": "TEXT",
            "sla_warning_sent_at": "TEXT",
            "reassignment_count": "INTEGER NOT NULL DEFAULT 0",
        }
        for column, definition in migrations.items():
            if column not in columns:
                db.execute(f"ALTER TABLE tickets ADD COLUMN {column} {definition}")

        approval_columns = {
            row["name"] for row in db.execute("PRAGMA table_info(approvals)").fetchall()
        }
        if "approver_id" not in approval_columns:
            db.execute("ALTER TABLE approvals ADD COLUMN approver_id INTEGER REFERENCES users(id)")

        notification_columns = {
            row["name"] for row in db.execute("PRAGMA table_info(notifications)").fetchall()
        }
        for column, definition in (
            ("user_id", "INTEGER REFERENCES users(id)"),
            ("sent_at", "TEXT"),
        ):
            if column not in notification_columns:
                db.execute(f"ALTER TABLE notifications ADD COLUMN {column} {definition}")

        db.executemany(
            "INSERT OR IGNORE INTO teams(name, category) VALUES (?, ?)",
            TEAMS,
        )
        sla_hours = {
            "Kritik": 1,
            "Yuksek": 4,
            "Yüksek": 4,
            "Orta": 8,
            "Dusuk": 24,
            "Düşük": 24,
        }
        tickets = db.execute(
            "SELECT id, priority FROM tickets WHERE sla_due_at IS NULL AND priority IS NOT NULL"
        ).fetchall()
        for ticket in tickets:
            hours = sla_hours.get(ticket["priority"], 24)
            db.execute(
                "UPDATE tickets SET sla_due_at=datetime(created_at, ?) WHERE id=?",
                (f"+{hours} hours", ticket["id"]),
            )
        db.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets(status);
            CREATE INDEX IF NOT EXISTS idx_tickets_requester ON tickets(requester_id);
            CREATE INDEX IF NOT EXISTS idx_approvals_pending ON approvals(decision, ticket_id);
            CREATE INDEX IF NOT EXISTS idx_notifications_user ON notifications(user_id, sent_at);
            CREATE INDEX IF NOT EXISTS idx_comments_ticket ON comments(ticket_id, created_at);
            """
        )


def dict_rows(rows) -> list[dict]:
    return [dict(row) for row in rows]

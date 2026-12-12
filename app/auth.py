import hashlib
import hmac
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone

from app.database import connect

ROLES = {"employee", "technician", "approver", "admin"}
SESSION_COOKIE = "akilli_session"
SESSION_HOURS = 12
PASSWORD_ITERATIONS = 310_000
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]{3,64}$")


def hash_password(password: str) -> str:
    if not 10 <= len(password) <= 256:
        raise ValueError("Parola 10-256 karakter arasında olmalıdır.")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS
    )
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algorithm, iteration_text, salt_hex, digest_hex = stored_hash.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iteration_text)
        if not 100_000 <= iterations <= 2_000_000:
            return False
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), iterations
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def _session_hash(token: str) -> str:
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def public_user(row: sqlite3.Row | dict) -> dict:
    return {
        "id": row["id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "role": row["role"],
        "team_id": row["team_id"],
        "active": bool(row["active"]),
    }


def user_count() -> int:
    with connect() as db:
        return int(db.execute("SELECT COUNT(*) FROM users").fetchone()[0])


def create_initial_admin(username: str, full_name: str, password: str) -> dict:
    username = username.strip().lower()
    full_name = full_name.strip()
    password_hash = hash_password(password)
    if not USERNAME_PATTERN.fullmatch(username):
        raise ValueError("Kullanıcı adı 3-64 harf, rakam, nokta, alt çizgi veya tire içermelidir.")
    if not full_name or len(full_name) > 100:
        raise ValueError("Ad soyad 1-100 karakter arasında olmalıdır.")

    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT COUNT(*) FROM users").fetchone()[0]:
            raise ValueError("İlk yönetici daha önce oluşturulmuş.")
        cursor = db.execute(
            """
            INSERT INTO users(username, full_name, password_hash, role)
            VALUES (?, ?, ?, 'admin')
            """,
            (username, full_name, password_hash),
        )
        return public_user(
            db.execute("SELECT * FROM users WHERE id=?", (cursor.lastrowid,)).fetchone()
        )


def create_user(
    username: str,
    full_name: str,
    password: str,
    role: str,
    team_id: int | None = None,
) -> dict:
    username = username.strip().lower()
    full_name = full_name.strip()
    if not USERNAME_PATTERN.fullmatch(username):
        raise ValueError("Kullanıcı adı geçersiz.")
    if not full_name or len(full_name) > 100:
        raise ValueError("Ad soyad 1-100 karakter arasında olmalıdır.")
    if role not in ROLES - {"admin"}:
        raise ValueError("Bu ekrandan yalnızca çalışan, teknisyen veya onaylayıcı eklenebilir.")
    if role == "technician" and team_id is None:
        raise ValueError("Teknisyen için bir ekip seçilmelidir.")
    password_hash = hash_password(password)
    with connect() as db:
        if team_id is not None and db.execute(
            "SELECT 1 FROM teams WHERE id=?", (team_id,)
        ).fetchone() is None:
            raise ValueError("Seçilen ekip bulunamadı.")
        try:
            cursor = db.execute(
                """
                INSERT INTO users(username, full_name, password_hash, role, team_id)
                VALUES (?, ?, ?, ?, ?)
                """,
                (username, full_name, password_hash, role, team_id),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("Bu kullanıcı adı zaten kayıtlı.") from exc
        return public_user(
            db.execute("SELECT * FROM users WHERE id=?", (cursor.lastrowid,)).fetchone()
        )


def login(username: str, password: str) -> tuple[str, dict] | None:
    with connect() as db:
        user = db.execute(
            "SELECT * FROM users WHERE username=? COLLATE NOCASE AND active=1",
            (username.strip(),),
        ).fetchone()
    if user is None or not verify_password(password, user["password_hash"]):
        return None

    token = secrets.token_urlsafe(32)
    token_hash = _session_hash(token)
    expires_at = (datetime.now(timezone.utc) + timedelta(hours=SESSION_HOURS)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    with connect() as db:
        db.execute("DELETE FROM sessions WHERE expires_at <= datetime('now')")
        db.execute(
            "INSERT INTO sessions(token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (token_hash, user["id"], expires_at),
        )
    return token, public_user(user)


def get_session_user(token: str | None) -> dict | None:
    if not token or len(token) > 128:
        return None
    token_hash = _session_hash(token)
    with connect() as db:
        row = db.execute(
            """
            SELECT users.* FROM sessions
            JOIN users ON users.id=sessions.user_id
            WHERE sessions.token_hash=? AND sessions.expires_at > datetime('now')
              AND users.active=1
            """,
            (token_hash,),
        ).fetchone()
    return public_user(row) if row else None


def logout(token: str | None) -> None:
    if not token or len(token) > 128:
        return
    with connect() as db:
        db.execute("DELETE FROM sessions WHERE token_hash=?", (_session_hash(token),))


def list_users() -> list[dict]:
    with connect() as db:
        rows = db.execute(
            """
            SELECT users.id, username, full_name, role, team_id, active, teams.name AS team
            FROM users LEFT JOIN teams ON teams.id=users.team_id
            ORDER BY users.id
            """
        ).fetchall()
    return [dict(row) for row in rows]

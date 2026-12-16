"""Persistance des conversations dans une base SQLite (bonus)."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

DB_PATH = "conversations.db"


@contextmanager
def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    """Crée les tables si elles n'existent pas encore."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                model TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations (id)
            )
            """
        )


def create_conversation(model: str, title: str = "Nouvelle conversation") -> int:
    """Crée une conversation et retourne son identifiant."""
    with _connect() as conn:
        cursor = conn.execute(
            "INSERT INTO conversations (title, model, created_at) VALUES (?, ?, ?)",
            (title, model, _now()),
        )
        return cursor.lastrowid


def save_message(conversation_id: int, role: str, content: str) -> None:
    """Enregistre un message dans une conversation existante."""
    with _connect() as conn:
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) "
            "VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, _now()),
        )


def list_conversations() -> list[sqlite3.Row]:
    """Retourne toutes les conversations, les plus récentes en premier."""
    with _connect() as conn:
        return conn.execute(
            "SELECT * FROM conversations ORDER BY created_at DESC"
        ).fetchall()


def get_messages(conversation_id: int) -> list[sqlite3.Row]:
    """Retourne les messages (hors prompt système) d'une conversation."""
    with _connect() as conn:
        return conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? AND role != 'system' "
            "ORDER BY id ASC",
            (conversation_id,),
        ).fetchall()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()

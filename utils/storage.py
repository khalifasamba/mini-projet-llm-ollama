"""Persistance des conversations dans une base SQLite (bonus)."""

import json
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
                response_time_seconds REAL,
                FOREIGN KEY (conversation_id) REFERENCES conversations (id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding TEXT NOT NULL,
                created_at TEXT NOT NULL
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


def save_message(
    conversation_id: int,
    role: str,
    content: str,
    response_time_seconds: float | None = None,
) -> None:
    """Enregistre un message dans une conversation existante.

    response_time_seconds : durée de génération de la réponse (messages
    "assistant" uniquement), utilisée pour les statistiques d'utilisation.
    """
    with _connect() as conn:
        conn.execute(
            "INSERT INTO messages "
            "(conversation_id, role, content, created_at, response_time_seconds) "
            "VALUES (?, ?, ?, ?, ?)",
            (conversation_id, role, content, _now(), response_time_seconds),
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


def get_stats() -> dict:
    """Calcule des statistiques globales d'utilisation de l'assistant."""
    with _connect() as conn:
        total_conversations = conn.execute(
            "SELECT COUNT(*) AS n FROM conversations"
        ).fetchone()["n"]

        total_user = conn.execute(
            "SELECT COUNT(*) AS n FROM messages WHERE role = 'user'"
        ).fetchone()["n"]

        total_assistant = conn.execute(
            "SELECT COUNT(*) AS n FROM messages WHERE role = 'assistant'"
        ).fetchone()["n"]

        total_characters = conn.execute(
            "SELECT COALESCE(SUM(LENGTH(content)), 0) AS n "
            "FROM messages WHERE role = 'assistant'"
        ).fetchone()["n"]

        avg_response_time = conn.execute(
            "SELECT AVG(response_time_seconds) AS avg_time FROM messages "
            "WHERE role = 'assistant' AND response_time_seconds IS NOT NULL"
        ).fetchone()["avg_time"]

        usage_by_model = conn.execute(
            "SELECT model, COUNT(*) AS n FROM conversations "
            "GROUP BY model ORDER BY n DESC"
        ).fetchall()

        return {
            "total_conversations": total_conversations,
            "total_messages": total_user + total_assistant,
            "total_user_messages": total_user,
            "total_assistant_messages": total_assistant,
            "total_characters_generated": total_characters,
            "avg_response_time_seconds": avg_response_time,
            "usage_by_model": [dict(row) for row in usage_by_model],
        }


def save_document_chunk(
    filename: str, chunk_index: int, content: str, embedding: list[float]
) -> None:
    """Enregistre un segment de document indexé avec son embedding (RAG)."""
    with _connect() as conn:
        conn.execute(
            "INSERT INTO document_chunks "
            "(filename, chunk_index, content, embedding, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (filename, chunk_index, content, json.dumps(embedding), _now()),
        )


def list_documents() -> list[dict]:
    """Retourne la liste des documents indexés avec leur nombre de segments."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT filename, COUNT(*) AS chunks FROM document_chunks "
            "GROUP BY filename ORDER BY filename"
        ).fetchall()
        return [dict(row) for row in rows]


def get_all_document_chunks() -> list[dict]:
    """Retourne tous les segments indexés, embeddings décodés en liste de floats."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT filename, chunk_index, content, embedding FROM document_chunks"
        ).fetchall()
        return [
            {
                "filename": row["filename"],
                "chunk_index": row["chunk_index"],
                "content": row["content"],
                "embedding": json.loads(row["embedding"]),
            }
            for row in rows
        ]


def delete_document(filename: str) -> None:
    """Supprime tous les segments indexés d'un document."""
    with _connect() as conn:
        conn.execute("DELETE FROM document_chunks WHERE filename = ?", (filename,))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()

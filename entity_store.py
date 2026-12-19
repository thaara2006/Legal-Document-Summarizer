
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_ROOT / "legal_entities.db"


def initialize_database():
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS legal_entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL,
                original_value TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                normalized_value TEXT,
                source_text TEXT,
                start_position INTEGER,
                end_position INTEGER
            )
        """)


def save_entities(document_id, entities):
    initialize_database()

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.executemany("""
            INSERT INTO legal_entities (
                document_id,
                original_value,
                entity_type,
                normalized_value,
                source_text,
                start_position,
                end_position
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, [
            (
                document_id,
                item["original_value"],
                item["entity_type"],
                item["normalized_value"],
                item["source_text"],
                item["start_position"],
                item["end_position"],
            )
            for item in entities
        ])


def get_entities(document_id):
    initialize_database()

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT original_value, entity_type, normalized_value,
                source_text, start_position, end_position
            FROM legal_entities
            WHERE document_id = ?
            ORDER BY start_position
        """, (document_id,)).fetchall()

    return [dict(row) for row in rows]

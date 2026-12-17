
import sqlite3
from pathlib import Path

DB_PATH = Path("data/users.db")


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def init_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS persons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                milvus_id INTEGER UNIQUE NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.commit()


def add_person(name: str, milvus_id: int):
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO persons (name, milvus_id)
            VALUES (?, ?)
            """,
            (name, milvus_id)
        )

        connection.commit()
        return cursor.lastrowid


def get_person_by_milvus_id(milvus_id: int):
    with get_connection() as connection:
        return connection.execute(
            """
            SELECT id, name, milvus_id, created_at
            FROM persons
            WHERE milvus_id = ?
            """,
            (milvus_id,)
        ).fetchone()


def get_person_by_name(name: str):
    with get_connection() as connection:
        return connection.execute(
            """
            SELECT id, name, milvus_id, created_at
            FROM persons
            WHERE name = ?
            """,
            (name,)
        ).fetchone()

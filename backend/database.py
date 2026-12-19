import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from werkzeug.security import check_password_hash, generate_password_hash


# --------------------------------------------------
# Database configuration
# --------------------------------------------------

DATABASE_PATH = Path(__file__).resolve().parent / "legal_summarizer.db"


def _utc_now_iso():
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------
# Database connection
# --------------------------------------------------

@contextmanager
def get_db_connection():
    """Create a database connection and manage transactions."""
    connection = sqlite3.connect(str(DATABASE_PATH))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


# --------------------------------------------------
# Initialize database tables
# --------------------------------------------------

def init_db():
    """Create tables if they do not exist."""

    with get_db_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                username TEXT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Privacy by design: never store original documents or extracted full text.
        connection.execute("""
            CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                document_name TEXT NOT NULL,
                summary TEXT NOT NULL,
                summary_text TEXT,
                validation TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS password_reset_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                token_hash TEXT UNIQUE NOT NULL,
                expires_at TEXT NOT NULL,
                used_at TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_summaries_user_id
            ON summaries(user_id)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_reset_tokens_hash
            ON password_reset_tokens(token_hash)
        """)


# --------------------------------------------------
# Database migration
# --------------------------------------------------

def migrate_database():
    """
    Migrate existing tables safely while preserving user accounts and summary
    history, and permanently removing any stored original_text column/data.
    """

    init_db()
    dropped_original_text = False

    with get_db_connection() as connection:
        # Inspect users table
        user_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(users)"
            ).fetchall()
        }

        if "name" not in user_columns:
            connection.execute("ALTER TABLE users ADD COLUMN name TEXT")

        if "username" not in user_columns:
            connection.execute("ALTER TABLE users ADD COLUMN username TEXT")

        user_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(users)"
            ).fetchall()
        }

        if "name" in user_columns and "username" in user_columns:
            connection.execute("""
                UPDATE users
                SET name = username
                WHERE (name IS NULL OR name = '')
                  AND username IS NOT NULL
                  AND username != ''
            """)

            connection.execute("""
                UPDATE users
                SET username = name
                WHERE (username IS NULL OR username = '')
                  AND name IS NOT NULL
                  AND name != ''
            """)

        # Inspect summaries table
        summary_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(summaries)"
            ).fetchall()
        }

        if "user_id" not in summary_columns:
            connection.execute("ALTER TABLE summaries ADD COLUMN user_id INTEGER")

        if "document_name" not in summary_columns:
            connection.execute("ALTER TABLE summaries ADD COLUMN document_name TEXT")

        if "summary" not in summary_columns:
            connection.execute("ALTER TABLE summaries ADD COLUMN summary TEXT")

        if "summary_text" not in summary_columns:
            connection.execute("ALTER TABLE summaries ADD COLUMN summary_text TEXT")

        if "validation" not in summary_columns:
            connection.execute("ALTER TABLE summaries ADD COLUMN validation TEXT")

        if "created_at" not in summary_columns:
            connection.execute("ALTER TABLE summaries ADD COLUMN created_at TEXT")

        connection.execute("""
            UPDATE summaries
            SET summary_text = summary
            WHERE (summary_text IS NULL OR summary_text = '')
              AND summary IS NOT NULL
              AND summary != ''
        """)

        connection.execute("""
            UPDATE summaries
            SET summary = summary_text
            WHERE (summary IS NULL OR summary = '')
              AND summary_text IS NOT NULL
              AND summary_text != ''
        """)

        connection.execute("""
            UPDATE summaries
            SET document_name = 'Untitled document'
            WHERE document_name IS NULL OR document_name = ''
        """)

        # Rebuild summaries table if legacy original_text column exists so full
        # document text is completely removed from SQLite.
        summary_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(summaries)"
            ).fetchall()
        }

        if "original_text" in summary_columns:
            connection.execute("""
                CREATE TABLE summaries_migrated (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    document_name TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    summary_text TEXT,
                    validation TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                )
            """)

            connection.execute("""
                INSERT INTO summaries_migrated (
                    id,
                    user_id,
                    document_name,
                    summary,
                    summary_text,
                    validation,
                    created_at
                )
                SELECT
                    id,
                    user_id,
                    COALESCE(NULLIF(document_name, ''), 'Untitled document'),
                    COALESCE(NULLIF(summary, ''), COALESCE(summary_text, '')),
                    COALESCE(NULLIF(summary_text, ''), COALESCE(summary, '')),
                    validation,
                    COALESCE(created_at, CURRENT_TIMESTAMP)
                FROM summaries
            """)

            connection.execute("DROP TABLE summaries")
            connection.execute("ALTER TABLE summaries_migrated RENAME TO summaries")
            dropped_original_text = True

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_summaries_user_id
            ON summaries(user_id)
        """)

    # Reclaim freelist pages so dropped original_text bytes do not remain in the DB file.
    if dropped_original_text:
        conn = sqlite3.connect(str(DATABASE_PATH))
        try:
            conn.execute("VACUUM")
        finally:
            conn.close()

    print(f"Database initialized and migrated: {DATABASE_PATH}")


# --------------------------------------------------
# User functions
# --------------------------------------------------

def create_user(name, email, password):
    """Create a user with a securely hashed password."""
    clean_name = str(name).strip()
    clean_email = str(email).strip().lower()
    password_hash = generate_password_hash(password)

    with get_db_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO users (name, username, email, password_hash)
            VALUES (?, ?, ?, ?)
            """,
            (clean_name, clean_name, clean_email, password_hash),
        )

        return cursor.lastrowid


def get_user_by_username(username):
    """
    Find a user by username or legacy name.
    Tries an exact match first (preserving legacy case-distinct accounts),
    then falls back to a case-insensitive match when unambiguous.
    """
    clean_username = str(username).strip()

    with get_db_connection() as connection:
        exact = connection.execute(
            """
            SELECT *
            FROM users
            WHERE username = ? OR name = ?
            LIMIT 1
            """,
            (clean_username, clean_username),
        ).fetchone()
        if exact is not None:
            return exact

        matches = connection.execute(
            """
            SELECT *
            FROM users
            WHERE LOWER(COALESCE(username, name)) = LOWER(?)
            LIMIT 2
            """,
            (clean_username,),
        ).fetchall()
        return matches[0] if len(matches) == 1 else None


def username_exists(username):
    """Check case-insensitively whether a username is already registered."""
    clean_username = str(username).strip()

    with get_db_connection() as connection:
        row = connection.execute(
            """
            SELECT 1
            FROM users
            WHERE LOWER(COALESCE(username, '')) = LOWER(?)
               OR LOWER(COALESCE(name, '')) = LOWER(?)
            LIMIT 1
            """,
            (clean_username, clean_username),
        ).fetchone()
        return row is not None


def get_user_by_email(email):
    """Find a user by email (case-insensitive)."""
    clean_email = str(email).strip().lower()

    with get_db_connection() as connection:
        return connection.execute(
            "SELECT * FROM users WHERE LOWER(email) = LOWER(?) LIMIT 1",
            (clean_email,),
        ).fetchone()


def get_user_by_id(user_id):
    """Find a user by ID."""

    with get_db_connection() as connection:
        return connection.execute(
            "SELECT * FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()


def verify_password(user, password):
    """Verify a password against its stored hash."""

    if not user:
        return False

    stored_hash = user["password_hash"]

    try:
        return check_password_hash(stored_hash, password)
    except (TypeError, ValueError):
        return False


def update_user_password(user_id, new_password):
    """Update a user's password hash using Werkzeug's secure hashing."""
    password_hash = generate_password_hash(new_password)

    with get_db_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE users
            SET password_hash = ?
            WHERE id = ?
            """,
            (password_hash, user_id),
        )
        return cursor.rowcount > 0


# --------------------------------------------------
# Password reset token functions
# --------------------------------------------------

def create_password_reset_token(user_id, token_hash, expires_at_iso):
    """
    Store a hashed password reset token with expiration.
    Invalidates any previous unused reset tokens for the same user.
    """
    now_iso = _utc_now_iso()

    with get_db_connection() as connection:
        connection.execute(
            """
            UPDATE password_reset_tokens
            SET used_at = ?
            WHERE user_id = ? AND used_at IS NULL
            """,
            (now_iso, user_id),
        )

        cursor = connection.execute(
            """
            INSERT INTO password_reset_tokens (user_id, token_hash, expires_at)
            VALUES (?, ?, ?)
            """,
            (user_id, token_hash, expires_at_iso),
        )
        return cursor.lastrowid


def get_valid_password_reset_token(token_hash):
    """Return an active, unexpired, unused reset token row if valid."""
    now_iso = _utc_now_iso()

    with get_db_connection() as connection:
        return connection.execute(
            """
            SELECT id, user_id, expires_at, used_at
            FROM password_reset_tokens
            WHERE token_hash = ?
              AND used_at IS NULL
              AND expires_at > ?
            LIMIT 1
            """,
            (token_hash, now_iso),
        ).fetchone()


def consume_password_reset_token_and_update_password(token_hash, new_password):
    """
    Atomically validate a single-use reset token, mark it used, invalidate any
    remaining unused tokens for that user, and update the user's password hash.
    """
    now_iso = _utc_now_iso()
    password_hash = generate_password_hash(new_password)

    with get_db_connection() as connection:
        token_row = connection.execute(
            """
            SELECT id, user_id
            FROM password_reset_tokens
            WHERE token_hash = ?
              AND used_at IS NULL
              AND expires_at > ?
            LIMIT 1
            """,
            (token_hash, now_iso),
        ).fetchone()

        if token_row is None:
            return False

        consume_cursor = connection.execute(
            """
            UPDATE password_reset_tokens
            SET used_at = ?
            WHERE id = ? AND used_at IS NULL
            """,
            (now_iso, token_row["id"]),
        )

        if consume_cursor.rowcount != 1:
            return False

        connection.execute(
            """
            UPDATE password_reset_tokens
            SET used_at = ?
            WHERE user_id = ? AND used_at IS NULL
            """,
            (now_iso, token_row["user_id"]),
        )

        user_cursor = connection.execute(
            """
            UPDATE users
            SET password_hash = ?
            WHERE id = ?
            """,
            (password_hash, token_row["user_id"]),
        )

        return user_cursor.rowcount == 1


# --------------------------------------------------
# Summary functions (privacy-preserving: no original_text stored)
# --------------------------------------------------

def save_summary(user_id, document_name, summary_text, validation=None):
    """
    Save only the document filename, user ID, generated summary, and metadata.
    Original uploaded document bytes and full extracted text are never stored.
    """
    clean_name = (document_name or "").strip() or "Untitled document"

    with get_db_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO summaries (
                user_id,
                document_name,
                summary,
                summary_text,
                validation
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                user_id,
                clean_name,
                summary_text,
                summary_text,
                validation,
            ),
        )

        return cursor.lastrowid


def get_summaries_by_user(user_id):
    """Return all summaries belonging strictly to the given user."""

    with get_db_connection() as connection:
        return connection.execute(
            """
            SELECT
                id,
                user_id,
                document_name,
                COALESCE(
                    NULLIF(summary_text, ''),
                    summary
                ) AS summary_text,
                created_at
            FROM summaries
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (user_id,),
        ).fetchall()


def get_summary_by_id(summary_id, user_id):
    """Retrieve a summary strictly restricted to its owning user."""
    if user_id is None:
        return None

    with get_db_connection() as connection:
        return connection.execute(
            """
            SELECT
                id,
                user_id,
                document_name,
                COALESCE(
                    NULLIF(summary_text, ''),
                    summary
                ) AS summary_text,
                COALESCE(
                    NULLIF(summary_text, ''),
                    summary
                ) AS display_summary,
                created_at
            FROM summaries
            WHERE id = ? AND user_id = ?
            """,
            (summary_id, user_id),
        ).fetchone()


def delete_summary(summary_id, user_id):
    """Delete a summary only if it belongs to the specified user."""

    with get_db_connection() as connection:
        cursor = connection.execute(
            """
            DELETE FROM summaries
            WHERE id = ? AND user_id = ?
            """,
            (summary_id, user_id),
        )

        return cursor.rowcount > 0


# --------------------------------------------------
# Run migration when executed directly
# --------------------------------------------------

if __name__ == "__main__":
    migrate_database()

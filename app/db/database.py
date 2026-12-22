"""PostgreSQL database connection management for Supabase."""

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

import psycopg
from psycopg.rows import dict_row

from app.config import get_settings
from app.errors import DatabaseError
from app.logging_config import get_logger

logger = get_logger(__name__)
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class Database:
    """Thin psycopg v3 helper configured cleanly for Supabase PgBouncer pooler."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._schema_initialized = False

    def connect(self) -> psycopg.Connection:
        if not self.dsn:
            raise DatabaseError("SUPABASE_DB_URL is not configured.")
        try:
            # prepare_threshold=None ensures full compatibility with Supabase port 6543 transaction pooler
            return psycopg.connect(
                self.dsn,
                row_factory=dict_row,
                connect_timeout=8,
                prepare_threshold=None,
                autocommit=False,
            )
        except Exception as exc:
            logger.error("Failed to connect to Supabase PostgreSQL", extra={"event_data": {"error_type": type(exc).__name__}})
            raise DatabaseError("Could not connect to Supabase PostgreSQL.") from exc

    @contextmanager
    def session(self) -> Iterator[psycopg.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except DatabaseError:
            conn.rollback()
            raise
        except Exception as exc:
            conn.rollback()
            logger.error(
                "Database transaction failed",
                extra={"event_data": {"error_type": type(exc).__name__, "detail": str(exc)[:240]}},
            )
            raise DatabaseError("A database operation failed while saving or reading patrol data.") from exc
        finally:
            conn.close()

    def init_schema(self) -> bool:
        """Apply idempotent DDL from schema.sql to Supabase PostgreSQL."""
        if not self.dsn:
            logger.warning("Skipping schema init because SUPABASE_DB_URL is empty.")
            return False
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        try:
            with self.connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql)
                conn.commit()
            self._schema_initialized = True
            logger.info("Supabase PostgreSQL schema verified/initialized.")
            return True
        except Exception as exc:
            logger.error(
                "Schema initialization failed",
                extra={"event_data": {"error_type": type(exc).__name__, "detail": str(exc)[:240]}},
            )
            return False

    def ping(self) -> tuple[bool, Optional[str]]:
        if not self.dsn:
            return False, "SUPABASE_DB_URL is not configured."
        try:
            with self.connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1 AS ok")
                    cur.fetchone()
            return True, None
        except Exception as exc:
            return False, f"Database unreachable ({type(exc).__name__})."


_db_instance: Optional[Database] = None


def get_database() -> Database:
    global _db_instance
    if _db_instance is None:
        _db_instance = Database(get_settings().supabase_db_url)
    return _db_instance

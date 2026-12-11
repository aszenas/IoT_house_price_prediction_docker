import os

import psycopg
from psycopg.rows import dict_row

from .config import (
    POSTGRES_HOST,
    POSTGRES_PORT,
    POSTGRES_DB,
    POSTGRES_USER
)


def get_connection():
    """Create a PostgreSQL database connection."""

    password_file = os.getenv("POSTGRES_PASSWORD_FILE")

    if password_file:
        from pathlib import Path

        password = Path(password_file).read_text().strip()
    else:
        password = os.environ["POSTGRES_PASSWORD"]

    return psycopg.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=password,
        connect_timeout=5,
        row_factory=dict_row
    )


def check_database_connection():
    """Check whether the database is available."""

    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("SELECT 1 AS status;")
            result = cursor.fetchone()

    return result["status"] == 1
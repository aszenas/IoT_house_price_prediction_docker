import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")


def get_connection():
    """Create a PostgreSQL database connection."""

    return psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5433")),
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=5
    )


def main():
    """Test the database connection."""

    with get_connection() as conn:
        with conn.cursor() as cursor:

            cursor.execute("""
                SELECT current_database(), current_user;
            """)

            database, user = cursor.fetchone()

            print("Database connection successful.")
            print(f"Database: {database}")
            print(f"User: {user}")

            cursor.execute("""
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                ORDER BY table_name;
            """)

            tables = cursor.fetchall()

            print("\nAvailable tables:")

            for table in tables:
                print(f" - {table[0]}")


if __name__ == "__main__":
    main()
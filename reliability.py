import os
import psycopg
from psycopg import OperationalError


def check_database():

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        return {
            "status": "unavailable",
            "message": "DATABASE_URL is not configured"
        }

    try:
        with psycopg.connect(
            database_url,
            connect_timeout=3
        ) as connection:

            connection.execute("SELECT 1")

        return {
            "status": "connected",
            "message": "Database connection successful"
        }

    except OperationalError:
        return {
            "status": "unavailable",
            "message": "Could not connect to database"
        }
    
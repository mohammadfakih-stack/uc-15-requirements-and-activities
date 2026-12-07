"""UC-15's own SQL Server database: the connection settings, and the schema version the code expects.

Settings, as UC-108's: `UC15_DB` (a whole ODBC connection string) wins; otherwise MSSQL_SERVER, MSSQL_DATABASE,
MSSQL_DRIVER, MSSQL_USERNAME, MSSQL_PASSWORD from .env. No username means Windows sign-in. Nothing here prints a
setting or a credential.

The schema is made by `python -m storage.migrate`, never by the app: the app only checks that the database has
every migration this code needs (`missing_migrations`) and refuses to use storage otherwise.
"""
from __future__ import annotations

import os
import re
from typing import List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIGRATIONS = os.path.join(ROOT, "storage", "migrations")
_FILE = re.compile(r"^(\d{3})_[\w-]+\.sql$")


def load_env() -> None:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))


def params() -> dict:
    """The connection settings as MSSQLRepository takes them (`connection_string` when UC15_DB is set)."""
    load_env()
    e = os.environ
    if e.get("UC15_DB"):
        return {"connection_string": e["UC15_DB"]}
    return {"server": e.get("MSSQL_SERVER"), "database": e.get("MSSQL_DATABASE"), "driver": e.get("MSSQL_DRIVER"),
            "username": e.get("MSSQL_USERNAME"), "password": e.get("MSSQL_PASSWORD")}


def connection_string(p: dict, database: str = None) -> str:
    """The ODBC string for `p`; `database` replaces the configured one (e.g. master, to create the database)."""
    if p.get("connection_string"):
        text = p["connection_string"]
        if database:
            text = re.sub(r"(?i)(DATABASE|Initial Catalog)=[^;]*", f"DATABASE={database}", text)
        return text
    auth = f"UID={p['username']};PWD={p['password']};" if p.get("username") else "Trusted_Connection=yes;"
    return (f"DRIVER={p['driver']};SERVER={p['server']};DATABASE={database or p['database']};{auth}"
            f"TrustServerCertificate=yes;ConnectRetryCount=3;ConnectRetryInterval=5;")


def database_name(p: dict) -> str:
    if p.get("connection_string"):
        m = re.search(r"(?i)(?:DATABASE|Initial Catalog)=([^;]*)", p["connection_string"])
        return m.group(1).strip() if m else ""
    return p.get("database") or ""


def scrub(message: str, p: dict) -> str:
    """An error message with the connection settings blanked out."""
    for key, value in p.items():
        if value and key != "driver":
            message = message.replace(str(value), f"<{key}>")
    return message


def migrations() -> List[tuple]:
    """(version, name, path) for every file in storage/migrations, in order."""
    out = []
    for name in sorted(os.listdir(MIGRATIONS)):
        m = _FILE.match(name)
        if m:
            out.append((int(m.group(1)), name[:-4], os.path.join(MIGRATIONS, name)))
    return out


def missing_migrations(cursor) -> List[str]:
    """The migrations this code needs that the database hasn't recorded; [] when it is up to date. One SELECT."""
    cursor.execute("SELECT CASE WHEN OBJECT_ID('uc15.schema_version', 'U') IS NULL THEN 0 ELSE 1 END")
    if not cursor.fetchone()[0]:
        return [name for _, name, _ in migrations()]
    cursor.execute("SELECT version FROM uc15.schema_version")
    have = {row[0] for row in cursor.fetchall()}
    return [name for version, name, _ in migrations() if version not in have]

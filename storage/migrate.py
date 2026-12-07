"""Creates UC-15's own database and applies storage/migrations/ (tracker UC-15-T26). Never run by the app.

    python -m storage.migrate                       lists the migrations and which the database still needs
    python -m storage.migrate --apply               applies the ones it needs, each in one transaction
    python -m storage.migrate --create-database     creates the configured database first (READ_COMMITTED_SNAPSHOT
                                                    on), then applies; needs a login that may create databases
    --database NAME                                 use NAME instead of the configured database (e.g. uc15_test)

Connects with UC15_DB or the MSSQL_* settings in .env (storage/db.py); prints no settings or credentials. On a
server a DBA runs this, and UC-15's own login needs only read, write and execute on the uc15 schema.
"""
from __future__ import annotations

import re
import sys

from storage import db

_GO = re.compile(r"^\s*GO\s*$", re.I | re.M)
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,99}$")


def batches(text: str) -> list:
    """A migration's batches, split on GO lines; comment-only batches dropped."""
    out = []
    for part in _GO.split(text):
        code = "\n".join(line for line in part.splitlines() if not line.strip().startswith("--")).strip()
        if code:
            out.append(part.strip())
    return out


def _params(database: str = None) -> dict:
    p = db.params()
    if database:
        if not _NAME.match(database):
            raise SystemExit(f"--database: {database!r} is not a plain database name")
        p = dict(p)
        if p.get("connection_string"):
            p["connection_string"] = db.connection_string(p, database)
        else:
            p["database"] = database
    return p


def _connect(p: dict, database: str = None, autocommit: bool = False):
    import pyodbc
    return pyodbc.connect(db.connection_string(p, database), timeout=30, autocommit=autocommit)


def create_database(p: dict) -> bool:
    """Creates the database unless it exists, with READ_COMMITTED_SNAPSHOT on (polling never blocks the worker).
    True if created."""
    name = db.database_name(p)
    if not _NAME.match(name):
        raise SystemExit("the configured database name is not a plain name")
    conn = _connect(p, "master", autocommit=True)
    try:
        cur = conn.cursor()
        cur.execute("SELECT DB_ID(?)", (name,))
        if cur.fetchone()[0] is not None:
            return False
        cur.execute(f"CREATE DATABASE [{name}]")
        cur.execute(f"ALTER DATABASE [{name}] SET READ_COMMITTED_SNAPSHOT ON WITH ROLLBACK IMMEDIATE")
        return True
    finally:
        conn.close()


def pending(p: dict) -> list:
    conn = _connect(p)
    try:
        return db.missing_migrations(conn.cursor())
    finally:
        conn.close()


def apply(p: dict) -> list:
    """Applies every migration the database lacks, in order, each in one transaction. Returns their names."""
    todo = set(pending(p))
    done = []
    for _, name, path in db.migrations():
        if name not in todo:
            continue
        conn = _connect(p)
        try:
            cur = conn.cursor()
            for b in batches(open(path, encoding="utf-8").read()):
                cur.execute(b)
                while cur.nextset():
                    pass
            conn.commit()
            done.append(name)
        except Exception as e:
            conn.rollback()
            raise SystemExit(f"{name}: rolled back, nothing changed: {db.scrub(str(e), p)[:400]}")
        finally:
            conn.close()
    return done


def main(argv: list) -> int:
    database = argv[argv.index("--database") + 1] if "--database" in argv else None
    p = _params(database)
    where = db.database_name(p) or "(database)"
    if "--create-database" in argv:
        print(f"{where}: {'created' if create_database(p) else 'already there'}")
    if "--apply" in argv or "--create-database" in argv:
        done = apply(p)
        print(f"{where}: applied {', '.join(done) if done else 'nothing (up to date)'}")
        return 0
    todo = pending(p)
    for _, name, _ in db.migrations():
        print(f"{name}: {'needed' if name in todo else 'applied'}")
    return 1 if todo else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))

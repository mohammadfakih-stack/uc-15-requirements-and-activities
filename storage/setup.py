"""Runs storage/setup.sql, UC-15's one-off database setup (CHG-035).

    python -m storage.setup            prints the script, batch by batch; touches nothing
    python -m storage.setup --check    sends each batch to SQL Server to be checked, not run: SET PARSEONLY ON (syntax
                                       only), then SET NOEXEC ON (compiled against the real tables, not executed),
                                       inside a transaction that is always rolled back
    python -m storage.setup --apply    runs it, in one transaction: all of it or none of it

Connects with the MSSQL_* settings in .env; prints no settings or credentials. --apply is the user's to run, when
writes to the real database are approved (OI-13).
"""
from __future__ import annotations

import os
import re
import sys
from typing import List

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "setup.sql")
_GO = re.compile(r"^\s*GO\s*$", re.I | re.M)


def batches(text: str = None) -> List[str]:
    """The script's batches, split on GO lines, comment-only batches dropped."""
    text = open(SCRIPT, encoding="utf-8").read() if text is None else text
    out = []
    for part in _GO.split(text):
        code = "\n".join(line for line in part.splitlines() if not line.strip().startswith("--")).strip()
        if code:
            out.append(part.strip())
    return out


def _connect():
    import pyodbc
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
    e = os.environ
    auth = (f"UID={e['MSSQL_USERNAME']};PWD={e['MSSQL_PASSWORD']};" if e.get("MSSQL_USERNAME")
            else "Trusted_Connection=yes;")
    conn = pyodbc.connect(f"DRIVER={e['MSSQL_DRIVER']};SERVER={e['MSSQL_SERVER']};DATABASE={e['MSSQL_DATABASE']};"
                          f"{auth}TrustServerCertificate=yes;", timeout=30, autocommit=False)
    return conn


def _scrub(message: str) -> str:
    for k in ("MSSQL_SERVER", "MSSQL_USERNAME", "MSSQL_PASSWORD", "MSSQL_DATABASE"):
        if os.environ.get(k):
            message = message.replace(os.environ[k], f"<{k}>")
    return message


def check() -> int:
    """Each batch parsed, then compiled, never executed; the transaction is rolled back whatever happens. Returns the
    number of batches SQL Server refused."""
    conn = _connect()
    cur = conn.cursor()
    refused = 0
    try:
        for mode in ("PARSEONLY", "NOEXEC"):
            cur.execute(f"SET {mode} ON")
            for i, b in enumerate(batches(), start=1):
                try:
                    cur.execute(b)
                    while cur.nextset():
                        pass
                    print(f"{mode:9} batch {i:2}: ok")
                except Exception as ex:
                    refused += 1
                    print(f"{mode:9} batch {i:2}: REFUSED {_scrub(str(ex))[:300]}")
            cur.execute(f"SET {mode} OFF")
    finally:
        conn.rollback()
        conn.close()
    return refused


def apply() -> None:
    """The whole script in one transaction."""
    conn = _connect()
    cur = conn.cursor()
    try:
        for i, b in enumerate(batches(), start=1):
            cur.execute(b)
            print(f"batch {i:2}: done")
        conn.commit()
        print("committed")
    except Exception:
        conn.rollback()
        print("rolled back: nothing was changed")
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--apply" in sys.argv:
        apply()
    elif "--check" in sys.argv:
        sys.exit(1 if check() else 0)
    else:
        for i, b in enumerate(batches(), start=1):
            print(f"-- batch {i}\n{b}\nGO\n")

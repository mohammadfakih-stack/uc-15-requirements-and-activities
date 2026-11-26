"""API keys: one per caller, kept hashed in a YAML file outside version control (config/api_keys.yml by default).

Each key has a name (who it is, written to every log line and audit entry), a role, and for client keys the client.
The client always comes from the key, never from a request. A `gateway` key belongs to a front end's gateway: its
requests must name the signed-in person in headers, and only its requests may (api/app.py).

    python -m api.keys add uc2-backend service
    python -m api.keys add bank-a-portal client --client "Bank A"
    python -m api.keys add risknucleus gateway
    python -m api.keys list
"""
import argparse
import hashlib
import hmac
import os
import secrets
import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

import yaml

ROLES = ("service", "client", "reviewer", "admin", "gateway")


@dataclass(frozen=True)
class Viewer:
    """The signed-in person a `gateway` key's request names (headers set by the gateway, as UC-108's Ask)."""
    user: str
    department: Optional[str] = None
    roles: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Caller:
    name: str
    role: str
    client: Optional[str] = None
    person: Optional[Viewer] = None         # only on a `gateway` key's request, and always there

    @property
    def user(self) -> Optional[str]:
        return self.person.user if self.person else None


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _check(entries, path) -> List[dict]:
    from processor import feedback
    if not isinstance(entries, list):
        raise ValueError(f"{path}: expected a list of keys")
    names, out = set(), []
    for i, e in enumerate(entries):
        if not isinstance(e, dict) or set(e) - {"name", "role", "client", "sha256"}:
            raise ValueError(f"{path} entry {i}: only name, role, client and sha256")
        name, role, digest = e.get("name"), e.get("role"), e.get("sha256")
        if not (isinstance(name, str) and name.strip()) or name in names:
            raise ValueError(f"{path} entry {i}: a unique name is required")
        if role not in ROLES:
            raise ValueError(f"{path} {name}: role must be one of {ROLES}")
        if not (isinstance(digest, str) and len(digest) == 64):
            raise ValueError(f"{path} {name}: sha256 must be the key's 64-character hash")
        client = e.get("client")
        if (role == "client") != bool(client):
            raise ValueError(f"{path} {name}: a client key needs a client; other roles have none")
        names.add(name)
        out.append({"name": name, "role": role, "sha256": digest.lower(),
                    "client": feedback.client_key(client) if client else None})
    return out


def load(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return _check(yaml.safe_load(f) or [], path)


class KeyRing:
    """The keys file, re-read when it changes (a key added or removed needs no restart)."""

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._mtime = None
        self._entries: List[dict] = []

    def _fresh(self) -> List[dict]:
        mtime = os.path.getmtime(self.path) if os.path.exists(self.path) else None
        with self._lock:
            if mtime != self._mtime:
                self._entries, self._mtime = load(self.path), mtime
            return self._entries

    def lookup(self, key: Optional[str]) -> Optional[Caller]:
        if not key:
            return None
        digest = hash_key(key)
        found = None
        for e in self._fresh():                  # compare every entry, so timing doesn't tell which one is close
            if hmac.compare_digest(e["sha256"], digest):
                found = e
        return Caller(found["name"], found["role"], found["client"]) if found else None


def add(path: str, name: str, role: str, client: Optional[str] = None) -> str:
    """Adds a key and returns it. Only its hash is stored, so this is the one time it can be shown."""
    entries = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            entries = yaml.safe_load(f) or []
    key = "uc15_" + secrets.token_urlsafe(32)
    entry = {"name": name, "role": role, "sha256": hash_key(key)}
    if client:
        entry["client"] = client
    _check(entries + [entry], path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(entries + [entry], f, allow_unicode=True, sort_keys=False)
    return key


def main(argv=None):
    from api import settings
    parser = argparse.ArgumentParser(prog="python -m api.keys")
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="add a key and print it once")
    a.add_argument("name")
    a.add_argument("role", choices=ROLES)
    a.add_argument("--client")
    sub.add_parser("list", help="names and roles (never the keys)")
    args = parser.parse_args(argv)
    path = settings.load()["keys_file"]
    if args.cmd == "add":
        key = add(path, args.name, args.role, args.client)
        print(f"Key for {args.name} ({args.role}); shown once, store it safely:\n{key}")
    else:
        for e in load(path):
            print(e["name"], e["role"], e["client"] or "")


if __name__ == "__main__":
    main()

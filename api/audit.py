"""The API's audit log: one JSON line per event, append-only, each line carrying the hash of the line before it, so
an edited or removed line breaks the chain from that point (`verify`). It holds who, when, which job, fingerprints,
models, costs and decisions: never document text, findings or comments.

    python -m api.audit verify [path]
"""
import hashlib
import json
import os
import sys
import threading
from datetime import datetime, timezone
from typing import Optional, Tuple

GENESIS = "0" * 64


def _digest(prev: str, entry: dict) -> str:
    body = json.dumps(entry, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256((prev + body).encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._last = GENESIS
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self._last = json.loads(line)["hash"]

    def write(self, event: str, **fields) -> dict:
        with self._lock:
            entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": event,
                     **{k: v for k, v in fields.items() if v is not None}, "prev": self._last}
            entry["hash"] = _digest(self._last, entry)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self._last = entry["hash"]
            return entry


def verify(path: str) -> Tuple[bool, int, Optional[int]]:
    """(intact, lines checked, the first broken line number or None)."""
    prev, n = GENESIS, 0
    if not os.path.exists(path):
        return True, 0, None
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            try:
                entry = json.loads(line)
                digest = entry.pop("hash")
            except (ValueError, KeyError):
                return False, n, n
            if entry.get("prev") != prev or _digest(prev, entry) != digest:
                return False, n, n
            prev = digest
    return True, n, None


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "verify":
        sys.exit("usage: python -m api.audit verify [path]")
    from api import settings
    target = sys.argv[2] if len(sys.argv) > 2 else os.path.join(settings.load()["data_dir"], "audit.jsonl")
    ok, lines, broken = verify(target)
    print(f"{target}: {lines} line(s), " + ("intact" if ok else f"BROKEN at line {broken}"))
    sys.exit(0 if ok else 1)

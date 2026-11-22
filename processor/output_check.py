"""Checks on what the model returns (CHG-014): one JSON parser for every step, and a fixed
type, value set and length per field. A field that fails is replaced with a safe value and
named in its row's review_reasons; markup is stripped from model-written text, never from quotes."""
import json
import logging
import re
from typing import List, Optional

from processor.llm_client import UnreadableReply

logger = logging.getLogger(__name__)

# Fields with no known database width; the rest use their column's width (storage/mssql_repo.py).
LONG = 4000
REFERENCE_KINDS = ("repeals", "amends", "extends", "refers")

_MARKUP = re.compile(
    r"<\s*/?\s*(?:script|iframe|object|embed)\b[^>]*>"
    r"|\bon(?:load|error|click|dblclick|mouse\w*|key\w*|focus|blur|change|submit|input)\s*="
    r"|\b(?:javascript|vbscript)\s*:"
    r"|\bdata\s*:\s*text/html\S*", re.I)


def parse_json(text: str) -> dict:
    """The reply as a JSON object, code fences removed; anything else is UnreadableReply."""
    cleaned = re.sub(r'^```(?:json)?\s*', '', (text or "").strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r'\s*```$', '', cleaned)
    try:
        parsed = json.loads(cleaned)
    except Exception as e:
        logger.error(f"Failed to parse JSON: {e} | Raw: {cleaned[:200]}")
        raise UnreadableReply(str(e)) from e
    if not isinstance(parsed, dict):
        raise UnreadableReply(f"expected a JSON object, got {type(parsed).__name__}")
    return parsed


def reply_list(parsed: dict, key: str) -> list:
    """The reply's list under `key` ([] if empty or absent); any other value is UnreadableReply."""
    value = parsed.get(key)
    if not value:
        return []
    if not isinstance(value, list):
        raise UnreadableReply(f"'{key}' is not a list")
    return value


def boolean(value) -> Optional[bool]:
    """True or False, also from "true" / "false"; None for anything else."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


class Check:
    """Checks one row's fields and collects why any were changed."""

    def __init__(self):
        self.reasons: List[str] = []

    def text(self, value, field: str, cap: Optional[int] = LONG, markup: bool = True) -> str:
        """Text, with markup stripped (unless markup=False) and clipped to `cap` characters."""
        if value is None:
            return ""
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = str(value)
        if not isinstance(value, str):
            self.reasons.append(f"{field}: not text, left blank")
            return ""
        if markup:
            cleaned = _MARKUP.sub("", value)
            if cleaned != value:
                self.reasons.append(f"{field}: markup removed")
                value = cleaned
        if cap and len(value) > cap:
            self.reasons.append(f"{field}: clipped to {cap} characters")
            value = value[:cap - 1] + "…"
        return value

    def choice(self, value, field: str, allowed, default):
        """One of `allowed` (matched ignoring case), else `default`."""
        if isinstance(value, str):
            for a in allowed:
                if value.strip().casefold() == a.casefold():
                    return a
        what = "missing" if value in (None, "") else "invalid"
        to = "left blank" if default in (None, "") else f"set to {default}"
        self.reasons.append(f"{field}: {what}, {to}")
        return default

    def text_list(self, value, field: str, cap: Optional[int] = LONG) -> List[str]:
        """A list of text; a single string becomes a one-item list, other items are dropped."""
        if value is None or value == "":
            return []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            self.reasons.append(f"{field}: not a list, left empty")
            return []
        dropped = sum(1 for v in value if not isinstance(v, str))
        if dropped:
            self.reasons.append(f"{field}: {dropped} item(s) not text, dropped")
        return [t for t in (self.text(v, field, cap) for v in value if isinstance(v, str)) if t]

    def references(self, value, field: str, cap: Optional[int] = 500) -> List[dict]:
        """Cross-references as [{"to", "kind"}] (CHG-010); a plain string is one with no kind.
        A kind outside repeals / amends / extends / refers is left blank."""
        if value is None or value == "":
            return []
        if isinstance(value, (str, dict)):
            value = [value]
        if not isinstance(value, list):
            self.reasons.append(f"{field}: not a list, left empty")
            return []
        out, dropped, no_kind = [], 0, 0
        for item in value:
            to, kind = (item, None) if isinstance(item, str) else (
                (item.get("to"), item.get("kind")) if isinstance(item, dict) else (None, None))
            to = self.text(to, field, cap)
            if not to:
                dropped += 1
                continue
            kind = kind.strip().casefold() if isinstance(kind, str) else ""
            if kind not in REFERENCE_KINDS:
                no_kind += 1
                kind = ""
            out.append({"to": to, "kind": kind})
        if dropped:
            self.reasons.append(f"{field}: {dropped} item(s) unreadable, dropped")
        if no_kind:
            self.reasons.append(f"{field}: {no_kind} without a valid kind, left blank")
        return out

    def apply(self, row: dict, extra: Optional[List[str]] = None) -> dict:
        """Adds the reasons (and `extra`) to row's review_reasons and sets needs_manual_review."""
        add_reasons(row, self.reasons + (extra or []))
        return row


def add_reasons(row: dict, reasons: List[str]) -> None:
    """Flags `row` for review with `reasons`, keeping the ones it has; nothing if empty."""
    if reasons:
        row["review_reasons"] = list(dict.fromkeys(row.get("review_reasons", []) + reasons))
        row["needs_manual_review"] = True

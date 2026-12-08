"""The Requirement Register and Activity Register: read-only queries over UC-15's own database (suite plan item B1,
tracker UC-15-T28). Kept apart from the save path (mssql_repo.py), so a read never shares a save's transaction.

"Current" means the open span: a requirement whose RequirementSpan has no superseded_in_version_id; an activity whose
ActivitySpan is open and whose requirement is current. Only needed activities are ever saved.

Every value is passed as a parameter; text search uses LIKE with the wildcards escaped. Paging is done in SQL.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import timezone
from typing import Dict, List, Optional, Tuple

from storage import db

_REQ_FROM = """
FROM uc15.Requirement r
JOIN uc15.RequirementSpan s ON s.requirement_id = r.requirement_id AND s.superseded_in_version_id IS NULL
JOIN uc15.regulation g ON g.regulation_id = r.regulation_id
JOIN uc15.regulation_version v ON v.version_id = s.introduced_in_version_id
LEFT JOIN uc15.RequirementType t ON t.requirement_type_id = r.requirement_type_id"""

_ACT_FROM = """
FROM uc15.Activity a
JOIN uc15.ActivitySpan x ON x.activity_id = a.activity_id AND x.superseded_in_version_id IS NULL
JOIN uc15.Requirement r ON r.requirement_id = a.requirement_id
JOIN uc15.RequirementSpan s ON s.requirement_id = r.requirement_id AND s.superseded_in_version_id IS NULL
JOIN uc15.regulation g ON g.regulation_id = r.regulation_id"""

_REGULATION = ("g.regulation_id", "g.title AS regulation_title", "g.regulator", "g.reference AS regulation_reference",
               "g.source AS regulation_source")

_REQ_COLUMNS = ("r.requirement_id",) + _REGULATION + (
    "r.title", "r.description", "r.source_reference", "t.name AS type", "r.nature", "r.disposition",
    "r.disposition_reason", "r.actor", "r.condition_text AS condition", "r.review_reasons", "r.found_by",
    "s.introduced_in_version_id", "v.publication_date")

_ACT_COLUMNS = ("a.activity_id", "a.title", "a.description", "a.frequency", "a.frequency_type", "a.priority",
                "a.evidence_expected", "a.suggested_activity_type", "a.suggested_department", "a.review_reasons",
                "r.requirement_id", "r.title AS requirement_title", "r.disposition") + _REGULATION

_REQ_ORDER = "g.title, g.regulation_id, r.requirement_id"
_ACT_ORDER = "g.title, g.regulation_id, r.requirement_id, a.activity_id"

_JSON = {"review_reasons", "source_refs", "cross_references"}


def like(text: str) -> str:
    """A LIKE pattern matching `text` anywhere, its wildcards taken literally."""
    return "%" + text.replace("[", "[[]").replace("%", "[%]").replace("_", "[_]") + "%"


def _needs_review(column: str) -> str:
    return f"({column} IS NOT NULL AND {column} <> '[]')"


class RegisterReader:
    def __init__(self, conn_params: dict):
        self._conn_str = db.connection_string(conn_params)

    @contextmanager
    def _cursor(self):
        import pyodbc
        conn = pyodbc.connect(self._conn_str, timeout=30)
        try:
            yield conn.cursor()
        finally:
            conn.close()

    @staticmethod
    def _rows(cur) -> List[dict]:
        names = [d[0] for d in cur.description]
        out = []
        for row in cur.fetchall():
            item = {}
            for name, value in zip(names, row):
                if name in _JSON:
                    value = json.loads(value) if value else []
                elif hasattr(value, "isoformat"):
                    value = value.replace(tzinfo=timezone.utc).isoformat(timespec="seconds")
                item[name] = value
            if "review_reasons" in item:
                item["needs_review"] = bool(item["review_reasons"])
            out.append(item)
        return out

    def _page(self, columns, source: str, where: List[str], args: list, order: str, page: int, size: int) -> dict:
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        with self._cursor() as cur:
            cur.execute(f"SELECT COUNT(*) {source}{clause}", args)
            total = cur.fetchone()[0]
            cur.execute(f"SELECT {', '.join(columns)} {source}{clause} ORDER BY {order} "
                        f"OFFSET ? ROWS FETCH NEXT ? ROWS ONLY", args + [(page - 1) * size, size])
            items = self._rows(cur)
        return {"total": total, "page": page, "size": size, "items": items}

    @staticmethod
    def _common(f: dict, text_columns: Tuple[str, str]) -> Tuple[List[str], list]:
        where, args = [], []
        for key, column in (("regulation_id", "g.regulation_id"), ("regulator", "g.regulator"),
                            ("source", "g.source")):
            if f.get(key) is not None:
                where.append(f"{column} = ?")
                args.append(f[key])
        if f.get("q"):
            where.append(f"({text_columns[0]} LIKE ? OR {text_columns[1]} LIKE ?)")
            args += [like(f["q"]), like(f["q"])]
        return where, args

    # ---- requirements ----------------------------------------------------------------------------------------- #
    @classmethod
    def _requirement_query(cls, filters: dict) -> Tuple[tuple, str, List[str], list]:
        """(columns, source, where, args) for current requirements under `filters`."""
        where, args = cls._common(filters, ("r.title", "r.description"))
        for key, column in (("type", "t.name"), ("disposition", "r.disposition"), ("nature", "r.nature")):
            if filters.get(key) is not None:
                where.append(f"{column} = ?")
                args.append(filters[key])
        if filters.get("review") is not None:
            where.append(_needs_review("r.review_reasons") if filters["review"]
                         else "NOT " + _needs_review("r.review_reasons"))
        columns = _REQ_COLUMNS + ("act.activity_id AS activity_id", "act.title AS activity_title",
                                  "act.priority AS activity_priority", "act.n AS activity_count")
        source = _REQ_FROM + """
OUTER APPLY (SELECT TOP 1 a.activity_id, a.title, a.priority, COUNT(*) OVER () AS n FROM uc15.Activity a
             JOIN uc15.ActivitySpan x ON x.activity_id = a.activity_id AND x.superseded_in_version_id IS NULL
             WHERE a.requirement_id = r.requirement_id ORDER BY a.activity_id) act"""
        return columns, source, where, args

    @staticmethod
    def _activity_headline(items: List[dict]) -> List[dict]:
        for item in items:
            aid, title, priority = (item.pop(k) for k in ("activity_id", "activity_title", "activity_priority"))
            item["activity"] = {"activity_id": aid, "title": title, "priority": priority} if aid else None
            item["activity_count"] = item["activity_count"] or 0
        return items

    def requirements(self, filters: dict, page: int, size: int) -> dict:
        """Current requirements, filtered and paged; each with its first current activity and how many it has.
        filters: regulation_id, regulator, source, type, disposition, nature, review (bool), q."""
        columns, source, where, args = self._requirement_query(filters)
        out = self._page(columns, source, where, args, _REQ_ORDER, page, size)
        self._activity_headline(out["items"])
        return out

    def requirement(self, requirement_id: int) -> Optional[dict]:
        """One requirement in full (current or not), its latest span, and its current activities."""
        columns = tuple(c for c in _REQ_COLUMNS) + (
            "r.source_refs", "r.cross_references", "r.created_on", "r.updated_on",
            "CASE WHEN s.superseded_in_version_id IS NULL THEN 1 ELSE 0 END AS [current]",
            "s.superseded_in_version_id")
        source = _REQ_FROM.replace(" AND s.superseded_in_version_id IS NULL", "")
        with self._cursor() as cur:
            cur.execute(f"SELECT TOP 1 {', '.join(columns)} {source} WHERE r.requirement_id = ? "
                        f"ORDER BY s.span_id DESC", (requirement_id,))
            rows = self._rows(cur)
            if not rows:
                return None
            item = rows[0]
            item["current"] = bool(item["current"])
            cur.execute("SELECT a.activity_id, a.title, a.description, a.frequency, a.frequency_type, a.priority, "
                        "a.evidence_expected, a.suggested_activity_type, a.suggested_department, a.review_reasons "
                        "FROM uc15.Activity a JOIN uc15.ActivitySpan x ON x.activity_id = a.activity_id "
                        "AND x.superseded_in_version_id IS NULL WHERE a.requirement_id = ? ORDER BY a.activity_id",
                        (requirement_id,))
            item["activities"] = self._rows(cur)
        return item

    # ---- activities ------------------------------------------------------------------------------------------- #
    @classmethod
    def _activity_query(cls, filters: dict) -> Tuple[List[str], list]:
        where, args = cls._common(filters, ("a.title", "a.description"))
        for key, column in (("priority", "a.priority"), ("frequency_type", "a.frequency_type"),
                            ("department", "a.suggested_department")):
            if filters.get(key) is not None:
                where.append(f"{column} = ?")
                args.append(filters[key])
        return where, args

    def activities(self, filters: dict, page: int, size: int) -> dict:
        """Current activities, filtered and paged, each with its requirement and regulation.
        filters: regulation_id, regulator, source, priority, frequency_type, department, q."""
        where, args = self._activity_query(filters)
        return self._page(_ACT_COLUMNS, _ACT_FROM, where, args, _ACT_ORDER, page, size)

    # ---- export ----------------------------------------------------------------------------------------------- #
    def export(self, table: str, filters: dict, limit: int) -> Tuple[List[dict], bool]:
        """Every row of one register table under `filters`, in page order, unpaged: (rows, over) where `over` means
        more than `limit` rows match and none are returned (the caller asks for narrower filters)."""
        if table == "requirements":
            columns, source, where, args = self._requirement_query(filters)
            order = _REQ_ORDER
        else:
            (where, args), columns, source, order = self._activity_query(filters), _ACT_COLUMNS, _ACT_FROM, _ACT_ORDER
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        with self._cursor() as cur:
            cur.execute(f"SELECT TOP (?) {', '.join(columns)} {source}{clause} ORDER BY {order}", [limit + 1] + args)
            items = self._rows(cur)
        if len(items) > limit:
            return [], True
        return (self._activity_headline(items) if table == "requirements" else items), False

    # ---- filter values ---------------------------------------------------------------------------------------- #
    def filter_values(self) -> dict:
        """What the register's filter boxes offer: the values present in the current register."""
        def distinct(cur, column: str, source: str) -> list:
            cur.execute(f"SELECT DISTINCT {column} {source} WHERE {column} IS NOT NULL ORDER BY {column}")
            return [r[0] for r in cur.fetchall()]

        with self._cursor() as cur:
            cur.execute(f"""
WITH req AS (SELECT r.regulation_id, COUNT(*) AS n {_REQ_FROM} GROUP BY r.regulation_id),
     act AS (SELECT g.regulation_id, COUNT(*) AS n {_ACT_FROM} GROUP BY g.regulation_id)
SELECT g.regulation_id, g.title, g.regulator, g.reference, g.source, req.n AS requirements, ISNULL(act.n, 0) AS activities
FROM uc15.regulation g JOIN req ON req.regulation_id = g.regulation_id
LEFT JOIN act ON act.regulation_id = g.regulation_id
ORDER BY g.title, g.regulation_id""")
            regulations = self._rows(cur)
            return {"regulations": regulations,
                    "regulators": sorted({r["regulator"] for r in regulations if r["regulator"]}),
                    "types": distinct(cur, "t.name", _REQ_FROM),
                    "dispositions": distinct(cur, "r.disposition", _REQ_FROM),
                    "natures": distinct(cur, "r.nature", _REQ_FROM),
                    "priorities": distinct(cur, "a.priority", _ACT_FROM),
                    "frequency_types": distinct(cur, "a.frequency_type", _ACT_FROM),
                    "departments": distinct(cur, "a.suggested_department", _ACT_FROM)}


def job_ids(rows: List[dict], latest: Dict[int, str]) -> List[dict]:
    """Each row with `job_id`: the caller's newest finished analysis of its regulation, or None."""
    for row in rows:
        row["job_id"] = latest.get(row.get("regulation_id"))
    return rows

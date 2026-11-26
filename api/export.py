"""A finished result as a file to download (A9): Excel (requirements, activities, about), CSV (one table) or JSON
(the full result, versioned). Every file says it was produced by AI, added here by code whatever the format.

Cell text comes from regulations and model output, so nothing in it may run as a formula when the file is opened:
Excel cells are always stored as text, and a CSV cell starting with = + - @ (or a tab or carriage return) gets a
leading apostrophe. CSV is UTF-8 with a byte-order mark, so Excel opens Arabic text correctly."""
import csv
import io
import json
import re
from typing import List, Optional, Tuple
from urllib.parse import quote

NOTICE = "Produced by AI models. A person should review it before relying on it."
FORMAT_VERSION = 1
MEDIA = {"xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
         "csv": "text/csv; charset=utf-8", "json": "application/json"}

REQUIREMENT_COLUMNS = [
    ("ID", "requirement_local_id"), ("Title", "title"), ("Description", "description"),
    ("Disposition", "disposition"), ("Disposition reason", "disposition_reason"), ("Type", "requirement_type"),
    ("Nature", "nature"), ("Actor", "actor"), ("Condition", "condition"), ("Quote", "quote"),
    ("Quote verified", "quote_verified"), ("Source document", "source_document"),
    ("Source reference", "source_reference"), ("Language", "language"), ("Needs review", "needs_manual_review")]
ACTIVITY_COLUMNS = [
    ("Requirement ID", "requirement_local_id"), ("Activity needed", "activity_needed"), ("Title", "title"),
    ("Description", "description"), ("Type", "suggested_activity_type"), ("Department", "suggested_department"),
    ("Priority", "priority"), ("Frequency", "frequency"), ("Frequency type", "frequency_type"),
    ("Evidence expected", "evidence_expected"), ("Needs review", "needs_manual_review"), ("Why not", "why_not")]
TABLES = {"requirements": REQUIREMENT_COLUMNS, "activities": ACTIVITY_COLUMNS}
_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def _value(v):
    """A field as one cell: yes/no for flags, JSON for lists and objects, text otherwise."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def rows(result: dict, table: str) -> Tuple[List[str], List[list]]:
    """(headings, rows) of one table."""
    columns = TABLES[table]
    return [h for h, _ in columns], [[_value(item.get(k)) for _, k in columns] for item in result.get(table) or []]


def has_activities(result: dict) -> bool:
    return "activities" in result


def to_xlsx(result: dict, about: List[Tuple[str, str]]) -> bytes:
    import openpyxl
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    book = openpyxl.Workbook()
    book.remove(book.active)
    for table in ("requirements", "activities"):
        if table == "activities" and not has_activities(result):
            continue
        sheet = book.create_sheet(table.capitalize())
        headings, data = rows(result, table)
        sheet.append([NOTICE])
        sheet["A1"].font = Font(italic=True)
        sheet.append(headings)
        for cell in sheet[2]:
            cell.font = Font(bold=True)
        for values in data:
            sheet.append(values)
        for row in sheet.iter_rows(min_row=3):
            for cell in row:
                if isinstance(cell.value, str):
                    cell.data_type = "s"            # text, never a formula
        sheet.freeze_panes = "A3"
        sheet.auto_filter.ref = f"A2:{get_column_letter(len(headings))}{max(sheet.max_row, 2)}"
    sheet = book.create_sheet("About")
    for label, value in [("Notice", NOTICE)] + about:
        sheet.append([label, value])
    for row in sheet.iter_rows():
        for cell in row:
            if isinstance(cell.value, str):
                cell.data_type = "s"
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def to_csv(result: dict, table: str) -> bytes:
    headings, data = rows(result, table)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow([NOTICE])
    writer.writerow(headings)
    for values in data:
        writer.writerow(["'" + v if isinstance(v, str) and v.startswith(_FORMULA_START) else v for v in values])
    return ("﻿" + out.getvalue()).encode("utf-8")


def to_json(result: dict, job: dict, disclosure: dict) -> bytes:
    return json.dumps({"format_version": FORMAT_VERSION, "job": job, "disclosure": disclosure, "result": result},
                      ensure_ascii=False, indent=1, default=str).encode("utf-8")


def file_name(title: Optional[str], job_id: str, fmt: str, table: Optional[str] = None) -> str:
    base = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", title or "").strip()[:100].strip() or job_id
    return f"{base} - {table}.{fmt}" if table else f"{base}.{fmt}"


def disposition(name: str) -> str:
    """Content-Disposition for a download: an ASCII fallback, and the UTF-8 name for browsers that read it."""
    fallback = name.encode("ascii", "ignore").decode().replace('"', "").strip() or "export"
    return f"attachment; filename=\"{fallback}\"; filename*=UTF-8''{quote(name)}"

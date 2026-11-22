"""What a caller sends for each document (CHG-022, stage A).

    {"source_document": "attachment_1",           # the label requirements cite
     "text": "...",                               # required: plain text, the fallback
     "file": "C:/.../regulation.pdf" or b"...",   # optional: the file itself (a path or its bytes)
     "file_name": "regulation.pdf",               # optional: gives the type when bytes are sent
     "html": "<h2>Article 1</h2><p>..."}          # optional: a crawled page's HTML (UC-2's content_html)

Only "text" is required, so a caller that sends text alone keeps working. The file and the HTML carry the
document's structure, and the text is used whenever they can't be read.

A caller that has already split the regulation (UC-108) sends its sections instead (CHG-008):

    {"source_document": "main_body",
     "sections": [{"id": "art-17", "reference": "Article 17", "text": "..."}, ...]}

They are used as given (no outline is searched for), "reference" is optional, and every requirement comes back
with its section's "section_id". text, file and html are then not needed and not used.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

FILE_TYPES = {".pdf": "pdf", ".docx": "docx"}


def _type_from_bytes(head: bytes) -> Optional[str]:
    if b"%PDF-" in head[:1024]:
        return "pdf"
    if head.startswith(b"PK\x03\x04"):          # a zip: a Word file when the name or contents say so
        return "zip"
    return None


def file_type(file, file_name: str = "") -> Optional[str]:
    """'pdf', 'docx' or None (not a type the reader takes). Decided by the file's first bytes, so a web page saved
    under a .pdf name (a failed download) is not taken for a PDF; the name tells a Word file from another zip."""
    if isinstance(file, (bytes, bytearray)):
        head = bytes(file[:1024])
        name = file_name
    else:
        with open(file, "rb") as f:
            head = f.read(1024)
        name = file_name or os.fspath(file)
    kind = _type_from_bytes(head)
    if kind == "zip":
        return "docx" if FILE_TYPES.get(os.path.splitext(name)[1].lower()) == "docx" else None
    return kind


def normalize(documents: List[Dict]) -> List[Dict]:
    """The documents as sent, each checked and given "file_type" (None when there's no usable file). A wrong value
    type is the caller's bug and raises ValueError; a file that can't be used (missing path, a type the reader
    doesn't take) is logged and dropped, and the document's text is used instead."""
    out = []
    for i, doc in enumerate(documents):
        if not isinstance(doc, dict):
            raise ValueError(f"documents[{i}] must be a dict, got {type(doc).__name__}")
        label = doc.get("source_document") or "main_body"
        text = doc.get("text")
        if text is not None and not isinstance(text, str):
            raise ValueError(f"'{label}': text must be a string, got {type(text).__name__}")
        html = doc.get("html")
        if html is not None and not isinstance(html, str):
            raise ValueError(f"'{label}': html must be a string, got {type(html).__name__}")
        file, name = doc.get("file"), doc.get("file_name") or ""
        if not isinstance(name, str):
            raise ValueError(f"'{label}': file_name must be a string, got {type(name).__name__}")
        kind = None
        if file is not None:
            if not isinstance(file, (str, bytes, bytearray, os.PathLike)):
                raise ValueError(f"'{label}': file must be a path or bytes, got {type(file).__name__}")
            if isinstance(file, (str, os.PathLike)) and not os.path.isfile(file):
                logger.warning(f"'{label}': file {os.fspath(file)!r} not found; its text is used instead")
                file = None
            else:
                kind = file_type(file, name)
                if kind is None:
                    logger.warning(f"'{label}': file is not a PDF or Word document; its text is used instead")
                    file = None
        sections = doc.get("sections")
        if sections is not None:
            _check_sections(label, sections)
        out.append(dict(doc, source_document=label, file=file, file_type=kind))
    return out


def _check_sections(label: str, sections) -> None:
    """A caller's own sections (CHG-008): a list of {"id", "text", "reference" (optional)}, ids unique."""
    if not isinstance(sections, list):
        raise ValueError(f"'{label}': sections must be a list, got {type(sections).__name__}")
    seen = set()
    for i, s in enumerate(sections):
        if not isinstance(s, dict):
            raise ValueError(f"'{label}': sections[{i}] must be a dict, got {type(s).__name__}")
        sid = s.get("id")
        if not isinstance(sid, (str, int)) or isinstance(sid, bool) or sid == "":
            raise ValueError(f"'{label}': sections[{i}] needs an id (text or a number)")
        if sid in seen:
            raise ValueError(f"'{label}': section id {sid!r} is used twice")
        seen.add(sid)
        if not isinstance(s.get("text"), str):
            raise ValueError(f"'{label}': section {sid!r}: text must be a string")
        if s.get("reference") is not None and not isinstance(s["reference"], str):
            raise ValueError(f"'{label}': section {sid!r}: reference must be a string")

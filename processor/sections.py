"""A document as a list of sections along its own structure (CHG-022, stage C).

Every input ends up in the same shape, whatever it came as:
- a file (PDF, Word): UC-108's reader (`reading/`), its clauses and its page-noise marks (CHG-025 for files);
- a crawled page's HTML, or plain text: UC-15's heading finder (processor/outline.py).

Each Section has its heading, the heading trail above it ("Part 2 > Article 17"), its level and its text. The noise
that was left out is counted per reason, so a run can say what it removed. Stage D's chunker packs the sections.
"""
from __future__ import annotations

import logging
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Section:
    heading: str                    # "" for text before the first heading
    trail: List[str]                # headings from the top down to this one, this one included
    level: int                      # 1 = top; 0 for text before the first heading
    text: str                       # the section's own text (lines joined with "\n"), not its sub-sections'
    id: object = None               # the caller's own section id, when the caller sent its sections (CHG-008)


@dataclass
class Outline:
    document: str                   # the caller's source_document label
    source: str                     # where the structure came from: "reader:<step>", "html", "text"
    sections: List[Section]
    noise: Dict[str, int] = field(default_factory=dict)    # reason -> characters left out
    confidence: Optional[float] = None    # the reader's own score (files only)
    review: bool = False                  # the reader's "check by hand" flag (files only)
    fallback: str = ""                    # why a richer input couldn't be used, when one was sent
    cleaning: Dict[str, int] = field(default_factory=dict)  # CHG-011: characters removed per kind, Arabic words repaired
    footnotes: int = 0                    # OI-42: characters of footnotes kept, in the "Footnotes" section at the end

    def report(self) -> dict:
        heads = [s for s in self.sections if s.heading]
        sizes = [len(s.text) for s in self.sections]
        return {"document": self.document, "source": self.source, "sections": len(self.sections),
                "headed": len(heads), "largest": max(sizes, default=0), "noise": dict(self.noise),
                "confidence": self.confidence, "review": self.review, "fallback": self.fallback,
                "cleaning": dict(self.cleaning), "footnotes": self.footnotes}


class ReaderUnavailable(RuntimeError):
    """The reader can't read this file (switched off, not a PDF, scanned without OCR, an error): use the next input."""


# ---------------------------------------------------------------- files: UC-108's reader

_EMPHASIS = __import__("re").compile(r"(?<![\w*])\*{1,3}(?=\S)|(?<=\S)\*{1,3}(?![\w*])")   # '**Goods**' -> 'Goods'


def _printed_label(item, first_line: Dict[int, str]) -> str:
    """A list item's label as the document prints it ('(a)', 'a.', '1)', '•'): the reader keeps only 'a', and
    regulations cite their parts by the printed form. Taken from the start of the item's first line."""
    import re
    label = item["label"]
    line = first_line.get(item.get("first"), "")
    if label.startswith("•"):                           # a bullet: the reader numbers them '•1', '•2' …
        m = re.match(r"^\s*([-–—•▪●*◦])", line)          # Arabic lists often print the dash touching the word
        return m.group(1) if m else "•"
    m = re.match(r"^\s*([(\[]?\s*" + re.escape(label) + r"\s*[.)\]:\-–]?)", line)
    return m.group(1).strip() if m else label


def _clause_text(c, first_line: Optional[Dict[int, str]] = None) -> str:
    """A clause's own text in reading order: paragraphs, list items with their labels as printed, tables as markdown
    rows, and text the reader found in pictures. Built with the reader's own helpers (reading/serialize.py)."""
    from reading.render import is_table
    from reading.serialize import clause_content, flatten_items
    first_line = first_line or {}
    starts = {it.id: (min(it.blocks) if it.blocks else None) for it in c.items}
    blocks = []                                         # each paragraph, table and list: one block
    for piece in clause_content(c, [None] * len(c.images)):
        kind = piece["type"]
        if kind == "paragraph":
            blocks.append(piece["text"])
        elif kind == "table":                           # rows kept, the reader's bold / italic marks dropped
            blocks.append(_EMPHASIS.sub("", piece["rich"]) if is_table(piece["rich"]) else piece["text"])
        elif kind == "items":                           # a list's items on lines of their own, as printed
            blocks.append("\n".join(f'{_printed_label(dict(it, first=starts.get(it["key"])), first_line)} {it["text"]}'
                                    for it in flatten_items(piece["items"])))
        elif piece.get("ocr_text"):
            blocks.append(piece["ocr_text"])
    # blocks are separated by a blank line, a paragraph break: it ends a sentence for requirement IDs, so two
    # paragraphs without a full stop (a title and its text, two table rows) never merge into one sentence
    return "\n\n".join(b.strip() for b in blocks if b and b.strip())


def from_file(document: str, file, file_type: str, use_docling: bool = True) -> Outline:
    """The reader on a file (a path or its bytes). Raises ReaderUnavailable when it can't read it."""
    from reading.orchestrator import NotPdf, orchestrate
    from reading.pdf_reader import ScannedPdf
    tmp = None
    try:
        if isinstance(file, (bytes, bytearray)):
            fd, tmp = tempfile.mkstemp(suffix="." + file_type)
            with os.fdopen(fd, "wb") as f:
                f.write(file)
            path = tmp
        else:
            path = os.fspath(file)
        try:
            blocks, _toc, clauses, _issues, report = orchestrate(path, use_docling=use_docling)
        except (NotPdf, ScannedPdf) as e:
            raise ReaderUnavailable(str(e)) from e
        except Exception as e:                          # the reader's own failure: never the whole analysis
            raise ReaderUnavailable(f"reader error: {type(e).__name__}: {str(e)[:200]}") from e
    finally:
        if tmp:
            os.remove(tmp)
    noise = Counter()
    notes = []
    contents_pages = {b.page for b in blocks if b.role == "noise" and b.noise_reason == "toc"}
    for b in blocks:
        if b.role == "noise" and b.noise_reason == "footnote" and not _contents_entry(b, contents_pages):
            notes.append((b.text or "").strip())       # OI-42: footnotes can hold definitions and duties: kept
        elif b.role == "noise":
            noise[b.noise_reason or "noise"] += len(b.text or "")
    first_line = {b.order: b.text for b in blocks}
    sections = [Section(heading=c.heading or "", trail=[t for t in (c.path or "").split(" > ") if t] or
                        ([c.heading] if c.heading else []), level=c.level if c.heading else 0,
                        text=_clause_text(c, first_line))
                for c in clauses]
    sections = [s for s in sections if s.heading or s.text.strip()]
    out = Outline(document=document, source=f"reader:{report['source']}", sections=sections, noise=dict(noise),
                  confidence=report.get("confidence"), review=bool(report.get("review")),
                  fallback=docling_failure(report))
    return with_footnotes(out, [n for n in notes if n])


def docling_failure(report: dict) -> str:
    """Why Docling couldn't be used, when it failed (not installed, out of time, crashed, offline without its models):
    the reader then used its own rules, and the run's reading report says so. Empty when Docling ran, was switched
    off, or wasn't needed."""
    for s in report.get("steps", []):
        if s.get("step") == "docling" and s.get("matched") is None and s.get("why") not in ("", None, "switched off"):
            return f"Docling: {s['why']}"
    return ""


FOOTNOTES = "Footnotes"
BARE_NUMBERS = re.compile(r"^[\d\s./\-–()]*$")


def _contents_entry(b, contents_pages) -> bool:
    """A block the reader marked as a footnote that is really part of a contents page (CHG-025 hand check: an
    Egyptian circular's contents lines were marked footnotes, so OI-42 kept its contents page): on a page whose
    contents the reader marked, or only numbers (page numbers, bare reference numbers): nothing to read."""
    return b.page in contents_pages or bool(BARE_NUMBERS.match(b.text or ""))


def with_footnotes(outline: Outline, notes: List[str]) -> Outline:
    """OI-42: the document's footnotes as one section, "Footnotes", at the end, at the top level, so they reach the
    model (they can hold definitions and duties) without breaking the sections that cite them."""
    text = "\n\n".join(n.strip() for n in notes if n and n.strip())
    text = re.sub(r"\A(?:foot|end)notes?\s*\n+", "", text, flags=re.I).strip()     # the page's own heading for them
    if text:
        levels = [s.level for s in outline.sections if s.heading and s.level > 0]
        outline.sections.append(Section(FOOTNOTES, [FOOTNOTES], min(levels) if levels else 1, text))
        outline.footnotes = len(text)
    return outline


# ---------------------------------------------------------------- one document, whichever way it came

def from_caller(document: str, sections: List[dict]) -> Outline:
    """A caller's own sections, used as given (CHG-008): each keeps its id, its reference is its heading."""
    out = []
    for s in sections:
        ref = (s.get("reference") or "").strip()
        out.append(Section(ref, [ref] if ref else [], 1 if ref else 0, s.get("text") or "", id=s["id"]))
    return Outline(document=document, source="caller", sections=out)


def outline_for(doc: dict, regulator: str = "", settings: Optional[dict] = None) -> Outline:
    """A normalised document (processor/documents.normalize) as sections: its file through the reader when there is
    one and the reader can read it, else its HTML, else its text. `fallback` says why a richer input wasn't used."""
    from processor import outline as ol
    from processor import reader_settings
    settings = settings or reader_settings.load()
    label = doc.get("source_document") or "main_body"
    if doc.get("sections") is not None:
        return from_caller(label, doc["sections"])
    why = []
    if doc.get("file") is not None:
        if not settings["enabled"]:
            why.append("reader switched off")
        else:
            reader_settings.apply(settings)
            try:
                return from_file(label, doc["file"], doc.get("file_type") or "pdf", use_docling=settings["docling"])
            except ReaderUnavailable as e:
                why.append(str(e)[:200])
                logger.warning(f"'{label}': {why[-1]}; using its {'HTML' if doc.get('html') else 'text'}")
    if why and not (doc.get("html") or "").strip() and not (doc.get("text") or "").strip():
        # a file alone (A10): with nothing to fall back on, an unread file must stop the run, not give nothing
        raise ValueError(f"'{label}': its file couldn't be read ({'; '.join(why)}) and it has no text to use instead")
    if (doc.get("html") or "").strip():
        result = ol.from_html(label, doc["html"], regulator)
    else:
        result = ol.from_text(label, doc.get("text") or "", regulator)
    result.fallback = "; ".join(why)
    return result

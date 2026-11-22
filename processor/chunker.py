"""Packing a document's sections into chunks of about a page, each with its context (CHG-023, stage D).

- Sections (processor/sections.py) are packed in order up to MAX_CHARS. A chunk closes early, once it is at least half
  full, when the next section starts a new top-level part (a Part or Chapter), so chunks follow the structure.
- A section longer than a chunk is split between its lines (clauses, list items, table rows), and a line longer than
  a chunk between its sentences: never mid-sentence, because requirement IDs are built from sentences.
- Each chunk has a context: the heading trail above its first section ("Part 2 > Chapter 3"), and for a section that
  continues from the chunk before, its heading and the lead-in line its list hangs from ("… shall obtain the
  following:"), or the header row of a table it continues. The model reads the context to know where the excerpt
  sits and who must act, but never extracts from it or quotes it: it is not part of the chunk's text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Tuple

from processor.sections import Outline, Section

MAX_CHARS = 3500                   # about a page, as before
FORCED_CUTS = [0]                  # running count of cuts inside a sentence (word boundaries), for reports
SENTENCE_END = re.compile(r"(?<=[.!?؟;])\s+(?=\S)")
TABLE_ROW = re.compile(r"^\s*\|")
TABLE_RULE = re.compile(r"^\s*\|[\s:|-]+\|\s*$")


@dataclass
class Chunk:
    text: str                                           # the excerpt: what the model extracts from and quotes
    context: str = ""                                   # where it sits; never extracted from
    headings: List[Tuple[int, str]] = field(default_factory=list)   # (offset in text, heading) for failures
    sections: List[int] = field(default_factory=list)   # indexes of the outline's sections it holds (any part of)
    starts: List[Tuple[int, int]] = field(default_factory=list)     # (offset in text, section index) where each begins


def _section_lines(s: Section) -> List[str]:
    """The heading line, then the text. When the text already starts with the heading (a heading that runs on into
    its first sentence: 'Article 2 No person …'), the heading isn't written twice: the sentence, and the requirement
    ID built from it, stays as the regulation prints it."""
    body = s.text.split("\n")                          # blank lines kept: they are paragraph breaks
    while body and not body[0].strip():
        body.pop(0)
    while body and not body[-1].strip():
        body.pop()
    if s.heading and not (body and body[0].lstrip().startswith(s.heading)):
        return [s.heading] + body
    return body


def _sentences(line: str) -> List[str]:
    return [p for p in SENTENCE_END.split(line) if p.strip()]


def _words(text: str, limit: int) -> List[str]:
    """A 'sentence' longer than a chunk (no sentence end in it: a flattened table, a list run together) cut at word
    boundaries: the last resort, so the model isn't sent text it would cut off itself."""
    out = []
    while len(text) > limit:
        at = text.rfind(" ", 0, limit)
        at = at if at > limit // 2 else limit
        out.append(text[:at].strip())
        text = text[at:].strip()
    return out + ([text] if text else [])


def _pieces(lines: List[str], limit: int) -> List[List[str]]:
    """Lines grouped into pieces of at most `limit` characters; a line longer than that is cut between sentences,
    and a sentence longer than that at word boundaries (counted in FORCED_CUTS)."""
    units = []
    for line in lines:
        if len(line) <= limit:
            units.append(line)
            continue
        for sentence in _sentences(line):
            if len(sentence) <= limit:
                units.append(sentence)
            else:
                cut = _words(sentence, limit)
                FORCED_CUTS[0] += len(cut) - 1
                units += cut
    pieces, cur, size = [], [], 0
    for u in units:
        if cur and size + len(u) + 1 > limit:
            pieces.append(cur)
            cur, size = [], 0
        cur.append(u)
        size += len(u) + 1
    if cur:
        pieces.append(cur)
    return pieces


def _carry(s: Section, done: List[str]) -> str:
    """Context for a section's continuation: its heading, the last lead-in line ending with ':' before the cut, and
    the header row of a table the cut falls inside."""
    parts = [f"(continued) {s.heading}"] if s.heading else ["(continued)"]
    lead = next((l for l in reversed(done) if l.rstrip().endswith((":", "：")) and not TABLE_ROW.match(l)), "")
    if lead:
        parts.append(f"Lead-in: {lead.strip()}")
    if done and TABLE_ROW.match(done[-1]):
        start = len(done) - 1
        while start > 0 and TABLE_ROW.match(done[start - 1]):
            start -= 1
        header = done[start]
        if not TABLE_RULE.match(header):
            parts.append(f"Table columns: {header.strip()}")
    return "\n".join(parts)


def pack(outline: Outline, max_chars: int = MAX_CHARS) -> List[Chunk]:
    """The outline's sections as chunks of at most max_chars (bar a single sentence longer than that)."""
    chunks: List[Chunk] = []
    cur_lines: List[str] = []
    cur = Chunk("")
    tops = [s.level for s in outline.sections if s.heading and s.level > 0]
    top = min(tops) if tops else None

    def close():
        nonlocal cur, cur_lines
        if cur_lines:
            cur.text = "\n".join(cur_lines)
            chunks.append(cur)
        cur_lines, cur = [], Chunk("")

    def size():
        return sum(len(l) + 1 for l in cur_lines)

    def start_context(s: Section) -> str:
        above = s.trail[:-1] if s.heading else s.trail
        return " > ".join(above)

    for i, s in enumerate(outline.sections):
        lines = _section_lines(s)
        if not lines:
            continue
        need = sum(len(l) + 1 for l in lines) + 1          # + the blank line that separates it from the last
        new_top = s.heading and s.level == top
        if cur_lines and (size() + need > max_chars or (new_top and size() >= max_chars // 2)):
            close()
        if not cur_lines:
            cur.context = start_context(s)
        if need <= max_chars - size():
            if cur_lines:
                cur_lines.append("")                       # a new section starts a new paragraph
            if s.heading:
                cur.headings.append((size(), s.heading))
            cur.sections.append(i)
            cur.starts.append((size(), i))
            cur_lines += lines
            continue
        # longer than what's left: on a chunk of its own, cut between lines, then sentences
        if cur_lines:
            close()
            cur.context = start_context(s)
        done: List[str] = []
        for n, piece in enumerate(_pieces(lines, max_chars)):
            while piece and not piece[0].strip():          # a cut at a paragraph break: no leading blank line
                piece = piece[1:]
            if not piece:
                continue
            if n:
                close()
                trail = start_context(s)
                cur.context = "\n".join(x for x in (trail, _carry(s, done)) if x)
            if s.heading:
                cur.headings.append((0, s.heading))
            cur.sections.append(i)
            cur.starts.append((0, i))
            cur_lines += piece
            done += piece
        close()
    close()
    return chunks

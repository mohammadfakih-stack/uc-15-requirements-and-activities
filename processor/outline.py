"""Finding a regulation's structure in HTML or plain text (CHG-022 / CHG-025, stage C).

Files go through UC-108's reader (processor/sections.from_file); this is for the rest:
- a crawled page's HTML: every paragraph, list item, table row and <br> becomes a line; <h1>-<h6> and bold are hints;
- plain text with line breaks: its lines;
- flattened text (no line breaks, as UC-2's crawlers used to send, or client data): split into lines at likely
  heading starts first, keeping a number only when it follows on from the last one and isn't a cross-reference.

Then the same steps for all: spot heading lines (tags, numbering and keyword styles, standalone bold lines), leave
out contents pages and known website sections (config/page_noise.yml), and give each heading a level and its trail.
"""
from __future__ import annotations

import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Tuple

import yaml

from processor.sections import Outline, Section

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Line:
    text: str
    tag: Optional[int] = None       # 1-6 for <h1>-<h6>
    bold: bool = False              # the whole line is bold (<strong>/<b>)
    kind: str = "p"                 # p, li, tr (a table row, cells joined with " | ")
    split: bool = False             # starts where split_long cut a long line at a heading start
    gap: bool = False               # a paragraph break before it: kept as a blank line, which ends a sentence
                                    # for requirement IDs (requirement_analyzer._SENTENCE_END)


# ---------------------------------------------------------------- heading styles

DIGIT = r"[0-9٠-٩۰-۹]"
ROMAN = r"[IVXLC]{1,6}"
AR_ORDINAL = (r"(?:ال)?(?:أول|اول|ثاني|ثان|ثالث|رابع|خامس|سادس|سابع|ثامن|تاسع|عاشر|حادي|"
              r"عشر|عشرون|عشرين|ثلاثون|أربعون|خمسون|مائة|مئة)[ةى]?")
KEYWORD_LEVEL = [                                 # level 1 = top
    (r"part|partie|title|titre|book|livre|الباب|الجزء|باب|schedule|annex(?:ure)?|appendix|ملحق|الملحق", 1),
    (r"chapter|chapitre|division|الفصل|فصل", 2),
    (r"sub-?chapter|sous-chapitre|subpart|sub-?division", 3),
    (r"section|sec\.|القسم|الفرع|فرع", 4),
    (r"sub-?section|sous-section", 5),
    (r"article|artikel|rule|regulation|paragraph|المادة|مادة", 6),
]
KEY = "|".join(k for k, _ in KEYWORD_LEVEL)
NUMBER_WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
                "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
WORD_NUM = r"(?:" + "|".join(NUMBER_WORDS) + r")\b"                       # FCA 'Part One: Flow diagram'
KEYWORD_HEAD = re.compile(
    rf"^\(?\s*({KEY})\s*\(?\s*({DIGIT}+(?:[.\-]{DIGIT}+)*[A-Z]?|{ROMAN}\b|{WORD_NUM}|[A-Z]\b|{AR_ORDINAL})\s*\)?\s*"
    rf"[.:)\-–—]?(?:\s|$)", re.I)
FCA_RULE = re.compile(r"^(\d{1,2}\.\d{1,3})([RGDE])(?=[A-Z\s])")        # FCA '1.1R The …', '2.1G If …' (R rule, G guidance)
SOURCEBOOK = re.compile(r"^([A-Z]{2,8})\s+(\d+(?:\.\d+[A-Z]?)+)\s+\S")             # FCA 'SYSC 1.1A.1 A firm'
DECIMAL = re.compile(rf"^({DIGIT}{{1,3}}(?:[.\-]{DIGIT}{{1,3}})*)([.:)])?\s+(\S.*)$")   # '1.6.2. Title', '2: Overview'
PROVISION = re.compile(rf"^({DIGIT}{{1,3}}(?:\.{DIGIT}{{1,3}})?)\s*\((\d{{1,3}})\)\s+\S")  # Canadian '5 (1) An ...'
LEADER = re.compile(r"(\.{4,}|…{2,}|\s\.\s\.\s\.)\s*\d*\s*$|\s{2,}\d{1,4}\s*$")       # contents page entries
CROSS_REF = re.compile(r"(?:section|sections|under|of|in|to|see|and|or|paragraph|article|subsection|pursuant|per|"
                       r"المادة|بالمادة|للمادة|في)\s*[(\[]?\s*$", re.I)
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
SHORT = 160                       # a heading line is at most this long
PROSE = 400                       # a paragraph this long under a website heading is the document's text (CHG-025)
# a heading line that goes on into a sentence: a directive or other verb after the label, or a sentence end
RUNS_ON = re.compile(r"\b(shall|must|may|will|is|are|means|applies|apply|has|have|includes?)\b|[.;]\s*\S.*[.;]\s*$|"
                     r"يجب|يلتزم|تلتزم|لا يجوز|يجوز", re.I)


STRONG_KEYWORD = re.compile(r"part|partie|title|titre|book|livre|schedule|annex(?:ure)?|appendix|chapter|chapitre|"
                            r"division|article|artikel|الباب|الجزء|باب|ملحق|الملحق|الفصل|فصل|المادة|مادة", re.I)


def _title_start(rest: str, most: int = 80) -> str:
    """The first words of a run-in heading's text, as its title: up to a sentence end or about `most` characters."""
    m = re.match(r"(.{1,%d}?)(?:[.:;](?:\s|$)|$)" % most, rest)
    title = (m.group(1) if m else rest[:most]).strip()
    return title if len(title) < most else title.rsplit(" ", 1)[0] + " …"


def _numbers(label: str) -> Tuple[int, ...]:
    """'1.6.2' -> (1, 6, 2); '1.1A.1' -> (1, 1, 1); 'Two' -> (2,); Arabic-Indic digits count as Western ones."""
    if label.lower() in NUMBER_WORDS:
        return (NUMBER_WORDS.index(label.lower()) + 1,)
    parts = re.split(r"[.\-]", label.translate(AR_DIGITS))
    return tuple(int(m.group()) for m in (re.match(r"\d+", p) for p in parts) if m)


def heading_style(line: Line) -> Optional[Tuple[int, str, Optional[Tuple]]]:
    """(level, label, numbers) when the line looks like a heading, else None. Levels: keywords 1-6, decimal
    numbering 6 + depth, a Canadian provision 7 + depth, a bold line 20; a tag gives its own level."""
    t = " ".join(unicodedata.normalize("NFKC", line.text).split())
    if not t or LEADER.search(t):
        return None
    long_line = len(t) > SHORT and not line.split
    m = KEYWORD_HEAD.match(t)
    if m:
        word = m.group(1).lower()
        if long_line and not STRONG_KEYWORD.fullmatch(word):
            return None                      # 'Subsection (2) does not apply …', 'Section 5 applies …': a sentence
        level = next(lv for k, lv in KEYWORD_LEVEL if re.fullmatch(k, word, re.I))
        num = m.group(2)
        return level, f"{m.group(1)} {num}", (word, _numbers(num)) if _numbers(num) else None
    m = SOURCEBOOK.match(t)
    if m and (len(t) <= SHORT * 3 or line.split):
        return 6 + m.group(2).count("."), f"{m.group(1)} {m.group(2)}", (m.group(1), _numbers(m.group(2)))
    m = FCA_RULE.match(t)
    if m and (len(t) <= SHORT or line.split):
        return 7 + m.group(1).count("."), m.group(1) + m.group(2), ("fca_rule", _numbers(m.group(1)))
    m = PROVISION.match(t)
    if m:
        return 7 + m.group(1).count("."), m.group(1), ("provision", _numbers(m.group(1)))
    m = DECIMAL.match(t)
    if m and (len(t) <= SHORT or line.split) and not t.endswith((";", ",")) and (
            m.group(2) in (".", ":") or "." in m.group(1) or line.tag or line.bold):     # '10) …' is a list item
        label = m.group(1) if len(t) <= SHORT else f"{m.group(1)} {_title_start(m.group(3))}"
        return 6 + m.group(1).count(".") + m.group(1).count("-"), label, ("decimal", _numbers(m.group(1)))
    if line.tag:
        return line.tag, "", None
    if line.bold and len(t) <= 100 and not t.endswith((":", ".", ";", ",")):
        return 20, "", None
    return None


# ---------------------------------------------------------------- getting lines

BLOCK = {"p", "li", "dt", "dd", "div", "section", "article", "blockquote", "pre", "caption", "figcaption",
         "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "dl", "table", "tbody", "thead", "tfoot", "main", "center"}
DROP = {"script", "style", "noscript", "nav", "footer", "aside", "form", "button", "svg", "template"}
# a <header> is dropped only when it is the page's banner (CHG-025 hand check: OSFI puts principle titles such as
# "Principle 4 – Disclosures should be consistent over time" in <header> inside the page body)
BANNER = re.compile(r"\b(?:banner|masthead|site-?header|page-?header|global-?header|gc-?header)\b", re.I)


def _is_banner(tag) -> bool:
    if tag.name != "header":
        return False
    marks = " ".join(tag.get("class", []) + [tag.get("id") or "", tag.get("role") or ""])
    return bool(BANNER.search(marks))


def html_lines(html: str) -> List[Line]:
    """One Line per paragraph, list item, table row, <br> and heading, in reading order."""
    from bs4 import BeautifulSoup, NavigableString, Tag
    soup = BeautifulSoup(html, "lxml")
    for t in soup.find_all(DROP):
        t.decompose()
    for t in soup.find_all(_is_banner):
        t.decompose()
    lines: List[Line] = []
    buf: List[str] = []
    bold_chars = [0]
    gap = [False]                    # the next line starts a new paragraph (after a block), not after a <br>

    def flush(tag=None, kind="p", br=False):
        text = " ".join("".join(buf).split())
        if text:
            same_list = kind == "li" and bool(lines) and lines[-1].kind == "li"     # a list's items stay together
            lines.append(Line(text, tag=tag, bold=bool(bold_chars[0]) and bold_chars[0] >= len(text) - 1,
                              kind=kind, gap=gap[0] and bool(lines) and not same_list))
            gap[0] = not br
        buf.clear()
        bold_chars[0] = 0

    def walk(node, bold=False):
        for child in node.children:
            if isinstance(child, NavigableString):
                if child.__class__.__name__ in ("Comment", "Doctype", "Declaration", "ProcessingInstruction"):
                    continue
                s = str(child)
                buf.append(s)
                if bold:
                    bold_chars[0] += len(" ".join(s.split()))
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name
            if name == "br":
                flush(br=True)
            elif name == "tr":
                flush()
                cells = [" ".join(c.get_text(" ").split()) for c in child.find_all(["td", "th"], recursive=False)]
                if any(cells):
                    lines.append(Line(" | ".join(cells), kind="tr", gap=bool(lines)))
                    gap[0] = True
            elif name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                flush()
                walk(child, bold)
                flush(tag=int(name[1]))
            elif name in BLOCK:
                flush()
                walk(child, bold)
                flush(kind="li" if name == "li" else "p")
            else:
                walk(child, bold or name in ("strong", "b"))
    walk(soup.body or soup)
    flush()
    return lines


MAX_STEP = {"provision": 25}      # how far a number may skip ahead; others 3. Canadian regulations skip many
                                  # (repealed sections, sections without a '(1)': 2, 6, 7, 8, 14 in SOR/2002-184)


def _sequence_ok(prev: Optional[Tuple], cur: Tuple, kind: str = "") -> bool:
    """cur can follow prev: the same numbering a step or a few on at some depth ('3' -> '4', '3.2' -> '3.3' or '4'
    or '3.2.1'), or the first of its kind starting low."""
    if prev is None:                  # a run starts low: 1-3, or 101-103 where sections are numbered by title (US)
        return len(cur) >= 1 and (cur[0] <= 3 or (cur[0] >= 100 and cur[0] % 100 <= 3))
    step = MAX_STEP.get(kind, 3)
    for depth in range(min(len(prev), len(cur))):
        if cur[:depth] == prev[:depth] and 1 <= cur[depth] - prev[depth] <= step:
            return True
    return cur[:len(prev)] == prev and len(cur) == len(prev) + 1 and cur[-1] == 1


RUN_IN = rf"{DIGIT}{{1,3}}(?:\.{DIGIT}{{1,3}})+\.?\s+[A-Z؀-ۿ]"         # '9.5.2.1 Main Concepts'
INLINE_KEYWORD = STRONG_KEYWORD.pattern + r"|section|sec\.|rule|regulation|paragraph"   # not 'subsection'
INLINE_START = re.compile(
    rf"(?<=[.:;!?\]\)])\s+(?=(?:{INLINE_KEYWORD})\s*\(?\s*(?:{DIGIT}|{ROMAN}\b|[A-Z]\b|{AR_ORDINAL})"
    rf"|{RUN_IN}|[A-Z]{{2,8}}\s+\d+(?:\.\d+[A-Z]?)+\s+[A-Z])"     # … or a sourcebook reference 'SYSC 1.1A.1 A firm'
    rf"|(?<=[a-z؀-ۿ)][.:])(?={RUN_IN})"            # no space after the full stop: 'risk.9.5.2.1 Main'
    rf"|(?<=[\])])(?={RUN_IN})"                      # straight after a reference: '[Basel, MAR21.1]9.5.2.2 Instr…'
    rf"|(?<=[a-z.:])(?=\d{{1,2}}\.\d{{1,3}}[RGDE][A-Z])"   # FCA rule run in: 'provisions1.1RThe …'
    rf"|\s+(?={DIGIT}{{1,3}}(?:\.{DIGIT}{{1,3}})?\s*\(1\)\s+[A-Z])", re.I)   # Canadian 'Definitions 2 (1) The …'


# CHG-024: a numbered heading straight after a title, with no full stop between, in flattened text: FCA 'MIFIDPRU
# 4.1 Application MIFIDPRU 4.1.1 This chapter applies …', PRA '… Counterparty Credit Risk Article 274 Exposure Value'.
# The word before is capitalised (a title's last word, not a sentence's 'under Article 5'); split_long still checks
# the numbering follows on and that it isn't a reference.
# Checked by hand on 270 new headings (2026-11-18): the keyword is capitalised and one that heads sections (not 'Rule',
# 'Book', 'Title': 'Fundamental Rule 7', 'The Green Book (2022)'), its number is followed by a capitalised title word
# (not 'An Article 109 undertaking must'), and the word before isn't a sentence's ('Where section 394 is …').
AFTER_TITLE = re.compile(rf"\b([A-Z][a-z]{{1,30}})\s+((?:Part|Chapter|Section|Article|Annex|Schedule|Appendix|Division)"
                         rf"\s+{DIGIT}[\w.]*\s+(?:[-–—:]\s*)?[A-Z]"
                         rf"|[A-Z]{{2,8}}\s+\d+(?:\.\d+[A-Z]?)+\s+[A-Z])")
NOT_A_TITLE_END = {"Where", "If", "When", "Unless", "Under", "See", "Per", "An", "A", "The", "This", "That", "These",
                   "Those", "Each", "Any", "All", "No", "In", "Of", "To", "By", "For", "With", "And", "Or", "As",
                   "Fundamental", "Note", "Close", "Also", "Both", "Its", "Their", "Our"}


def _after_title(para: str) -> List[int]:
    return [m.start(2) for m in AFTER_TITLE.finditer(para) if m.group(1) not in NOT_A_TITLE_END
            and not re.match(r"[IVXLC]+\s", m.group(2))]        # 'Solvency II 3.26' is a name and a paragraph number

LONG_LINE = 400                   # a line this long may hold headings run into its text
# a number followed by these is a reference, not a heading: 'Part 10 of the Municipal Government Act' (Alberta)
AFTER_REF = re.compile(r"^\S+\s*\(?\s*\S+?\s*\)?\s+(?:of|under|to|in|and|or)\s+(?:the|this|that|a|an|its)\b", re.I)


def _candidates(para: str) -> List[int]:
    """Where a heading might start inside a long line: this module's own patterns, and every heading start
    today's splitter finds (requirement_analyzer._find_header_positions, tuned on UC-2's sources). Each still has
    to pass the same checks in split_long, so a reference today's splitter accepts ('Part 10 of the …') is dropped."""
    from processor.requirement_analyzer import _find_header_positions      # here: that module will import this one
    cuts = {m.end() for m in INLINE_START.finditer(para)}
    cuts |= set(_after_title(para))                                # CHG-024: straight after a title, no full stop
    cuts |= {p for p in _find_header_positions(para) if p > 0}
    return sorted(cuts)


# ---------------------------------------------------------------- contents-guided split (CHG-024)
# Text without line breaks often opens with its own contents list ('Table of Contents Part 1 Interpretation …',
# 'In this guidance 1. …', 'In detail What does FOIA say? …', 'covering: Russia regulations Asset freezes …') whose
# titles come back later as the headings. Those titles are found again and the text is cut there: no model needed.
CONTENTS_MARK = re.compile(r"(?<!the )(?<!its )(?<!of )\b(?:table of contents|contents|in this (?:guidance|guide|"
                           r"document|section)|in detail|on this page|covering)\s*:?\s+(?=[A-Z0-9])", re.I)
ODD = re.compile(r"[^\w\s’'‘“”\"(),:;&/\-–—.?!]")      # a symbol no title has ('✓mandatory')
NUMBERS_END = re.compile(r"\d+\s+\d+\s*$")             # a table row's figures at the end ('… 2 7 14')
WEAK_END = re.compile(r"(?:[,;(\-–]|\b(?:and|or|of|the|to|in|for|with|by|on|at|a|an|that|which))\s*$", re.I)
CONTENTS_REACH = 0.3              # the contents list starts in the first 30% of the text …
CONTENTS_MAX = 20000              # … and within this many characters
ENTRY_SPLIT = re.compile(
    r"(?<=\?)\s+|\s+(?=(?:part|chapter|section|article|annex|schedule|appendix)\s+[0-9IVXLC]+\b)"
    r"|\s+(?=\d{1,3}(?:\.\d{1,3})*\.?\s+[A-Z])", re.I)
TITLE_WORDS = (2, 14)             # a contents entry's title, in words
BOUNDARY = re.compile(r"(?:^|[.?!:;)\]”\"]|\b[a-z]{0,3}\d+[a-z]?)\s*$", re.I)   # a sentence end, or a history note
#                                                                                 ('… s12') or a number before it


def _norm(s: str) -> str:
    return " ".join(s.split())


def _title_like(title: str) -> bool:
    """A contents entry's title: starts with a capital or a number, doesn't stop mid-phrase, mostly letters (not a
    table row: 'Institution ID ✓mandatory pic(X) … 2 7 14')."""
    letters = sum(ch.isalpha() for ch in title)
    return (title[:1].isupper() or title[:1].isdigit()) and not WEAK_END.search(title) \
        and letters >= 0.75 * len(title.replace(" ", "")) and not ODD.search(title) and not NUMBERS_END.search(title)


def contents_titles(text: str) -> List[Tuple[int, str]]:
    """(position, title) where the document's own contents titles come back in `text`, in order. Empty when the
    text has no contents list near its start or too few of its titles come back."""
    head = text[:min(CONTENTS_MAX, int(len(text) * CONTENTS_REACH) + 1)]
    m = CONTENTS_MARK.search(head)
    if not m:
        return []
    region = text[m.end():m.end() + 8000]
    entries = [e for e in ENTRY_SPLIT.split(region) if e and e.strip()]
    found, pos, misses, ro = [], m.end(), 0, 0
    body_start = None
    for raw in entries:
        ro = region.find(raw, ro) + len(raw)          # the end of this entry in the contents list
        if body_start is not None and m.end() + ro > body_start:
            break                                     # the list ended where its first title came back: body text
        e = _norm(raw)
        title = re.sub(r"^(?:(?:part|chapter|section|article|annex|schedule|appendix)\s+[0-9IVXLC]+|\d{1,3}(?:\.\d{1,3})*\.?)"
                       r"\s*[.:\-–—]?\s*", "", e, flags=re.I).strip() or e
        words = len(title.split())
        if not TITLE_WORDS[0] <= words <= TITLE_WORDS[1] or len(title) > 160 or not _title_like(title):
            misses += 1
            if misses >= 3 and found:
                break
            continue
        # its next occurrence after the contents list, at a heading-like boundary
        at = -1
        start = max(pos, m.end() + ro)               # after its own entry, and after the last title found
        for hit in re.finditer(re.escape(title), text[start:]):
            k = start + hit.start()
            if BOUNDARY.search(text[max(0, k - 12):k]):
                at = k
                break
        if at < 0:
            misses += 1
            if misses >= 3 and found:
                break
            continue
        if body_start is None:
            body_start = at
        found.append((at, title))
        pos = at + len(title)
        misses = 0
    # the contents list itself must hold the titles found (they come back after it, in order) and enough of them
    found = [(k, t) for k, t in found if body_start is not None and k >= body_start]
    return found if len(found) >= 3 else []


def _contents_cut(lines: List[Line]) -> List[Line]:
    """Long lines (text without line breaks) cut where their own contents titles come back (contents_titles): each
    title becomes a heading line, the text between stays as it was (split_long then finds numbered headings in it)."""
    out = []
    for line in lines:
        titles = contents_titles(line.text) if len(line.text) > LONG_LINE else []
        if not titles:
            out.append(line)
            continue
        prev = 0
        for at, title in titles:
            piece = line.text[prev:at].strip()
            if piece:
                out.append(Line(piece, line.tag, line.bold, line.kind, split=bool(prev), gap=line.gap and not prev))
            out.append(Line(title, tag=CONTENTS_TAG, split=True))
            prev = at + len(title)
        rest = line.text[prev:].strip()
        if rest:
            out.append(Line(rest, kind=line.kind, split=True))
    return out



CONTENTS_TAG = 3                  # a title found by its contents list heads its section as an <h3> would


def text_lines(text: str) -> List[Line]:
    """Lines of plain text, each marked when a blank line comes before it; lines over LONG_LINE characters
    (flattened text) are cut where the document's own contents titles come back (CHG-024), then at likely heading
    starts."""
    lines, gap = [], False
    for l in text.splitlines():
        if l.strip():
            lines.append(Line(l.strip(), gap=gap))
            gap = False
        else:
            gap = True
    return split_long(_contents_cut(lines))


def split_long(lines: List[Line]) -> List[Line]:
    """Long lines split at likely heading starts: after a sentence end, not after a cross-reference word, and only
    when the number follows on from the last one of its kind (across the whole document). Flattened crawler text,
    and HTML that runs a sub-heading into its paragraph ('…for market risk.9.5.2.1 Main Concepts')."""
    out = []
    last = {}
    for line in lines:
        if len(line.text) <= LONG_LINE:
            style = heading_style(line)
            if style and style[2]:
                last[style[2][0]] = style[2][1]            # keep the sequence going through short heading lines
            out.append(line)
            continue
        para = line.text
        pieces, start = [], 0
        opening = heading_style(Line(para[:SHORT * 2], split=True))       # the heading the text opens with, if any:
        if opening and opening[2] and opening[2][1] and opening[2][0] not in last:   # its numbering goes on from it
            last[opening[2][0]] = opening[2][1]
        titled = set(_after_title(para))
        for cut in _candidates(para):
            if cut <= start or CROSS_REF.search(para[max(0, cut - 40):cut]):
                continue
            ahead = para[cut:cut + SHORT * 2]
            style = heading_style(Line(ahead, split=True))
            if not style or not style[2] or AFTER_REF.match(ahead):
                continue
            kind, nums = style[2]
            colon = KEYWORD_HEAD.match(ahead) and re.match(r"[^:]{1,40}?\d\s*\)?\s*:", ahead)   # 'Article (1):'
            first_after_title = cut in titled and kind not in last     # 'Credit Risk Article 274 Exposure Value'
            if not nums or not (colon or first_after_title or _sequence_ok(last.get(kind), nums, kind)):
                continue
            last[kind] = nums
            pieces.append(para[start:cut])
            start = cut
        pieces.append(para[start:])
        for i, p in enumerate(pieces):                     # piece 0 is the text before the first cut
            if p.strip():
                out.append(Line(p.strip(), kind=line.kind, split=True) if i
                           else Line(p.strip(), line.tag, line.bold, line.kind, gap=line.gap))
    return out


# ---------------------------------------------------------------- page noise (CHG-025)

def page_noise(regulator: str = "") -> List[re.Pattern]:
    """Headings of website sections that aren't regulation text: config/page_noise.yml's `default` list, plus the
    regulator's own list when there is one."""
    path = os.path.join(ROOT, "config", "page_noise.yml")
    if not os.path.exists(path):
        path = os.path.join(ROOT, "config", "page_noise.example.yml")
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    pats = list(raw.get("default") or []) + list((raw.get("regulators") or {}).get(regulator.lower(), []) or [])
    return [re.compile(rf"^\s*(?:{p})\s*$", re.I) for p in pats]


# ---------------------------------------------------------------- building the outline

def _levelled(lines: List[Line], styles: list) -> list:
    """Levels on one scale. With heading tags, a tag gives the level and a heading found only by its style sits
    below every tag (6 + its own level). A bold line counts only when the document has fewer than 3 other headings
    (EDB marks signatures bold too)."""
    tagged = any(l.tag for l in lines)
    others = sum(1 for l, s in zip(lines, styles) if s and not (s[0] == 20 and not l.tag))
    out = []
    for l, s in zip(lines, styles):
        if s is None:
            out.append(None)
        elif s[0] == 20 and not l.tag and others >= 3:
            out.append(None)
        elif l.tag:
            out.append((l.tag,) + s[1:])
        else:
            out.append((s[0] + (6 if tagged else 0),) + s[1:])
    return out


PAGE_NO = re.compile(r"\s\d{1,4}\s*$")
CONTENTS_SHARE = 0.5      # of a run's titles that must come back later as headings


def _title_key(text: str) -> str:
    """A contents entry's title as it would head its section: up to a dash that starts a description ('Chapter 1:
    Governance – considers …'), else its first 40 characters; lower case, single spaces."""
    t = " ".join(text.split()).lower()
    for sep in (" – ", " — ", " - "):
        head = t.split(sep)[0]
        if sep in t and len(head) >= 15:
            return head
    return t[:40]


def _is_contents(lines: List[Line], styles: list, is_head: List[bool], i: int, j: int) -> bool:
    """CHG-025 hand check: a run of 5+ short heading lines is a contents page when its lines carry leaders or page
    numbers, or when most of its entries come back after it as the document's headings: the same title, the title
    without its number (Alberta: '43.6 Transfer of investment shares' heads its section as 'Transfer of investment
    shares'), or the same number heading a section ('Chapter 3'). A real numbered list (OSFI's list of return pages,
    a change log, a list of what each chapter changes) has neither, and is kept."""
    run = [k for k in range(i, j) if is_head[k]]
    if sum(1 for k in run if LEADER.search(lines[k].text) or PAGE_NO.search(lines[k].text)) >= len(run) / 2:
        return True
    later = [k for k in range(j, len(lines)) if isinstance(styles[k], tuple)]
    texts = [" ".join(lines[k].text.split()).lower() for k in later]
    labels = {styles[k][1].lower() for k in later if styles[k][1]}

    def back(k):
        label = (styles[k][1] or "") if isinstance(styles[k], tuple) else ""
        title = _title_key(lines[k].text)
        bare = title[len(label):].strip(" .:–—-").strip() if label and title.lower().startswith(label.lower()) else ""
        return (any(h.startswith(title) for h in texts) or (len(bare) >= 4 and any(h.startswith(bare) for h in texts))
                or (label.lower() in labels))
    return sum(1 for k in run if back(k)) >= CONTENTS_SHARE * len(run)


def outline(document: str, lines: List[Line], source: str, regulator: str = "") -> Outline:
    noise = Counter()
    styles = _levelled(lines, [heading_style(l) for l in lines])
    # contents pages: a run of 5+ short heading lines with almost no text between them (a heading line that carries
    # its provision's text, as flattened text gives, is content, not a contents entry)
    is_head = [s is not None and len(l.text) <= SHORT for l, s in zip(lines, styles)]
    i = 0
    while i < len(lines):
        if not is_head[i]:
            i += 1
            continue
        j, body = i, 0
        while j < len(lines) and (is_head[j] or len(lines[j].text) <= 12):
            body += 0 if is_head[j] else len(lines[j].text)
            j += 1
        heads = sum(is_head[i:j])
        if heads >= 5 and not any(l.tag for l in lines[i:j]) and _is_contents(lines, styles, is_head, i, j):
            for k in range(i, j):
                noise["toc"] += len(lines[k].text)
                styles[k] = "toc"
        i = max(j, i + 1)
    for k, l in enumerate(lines):
        if LEADER.search(l.text) and styles[k] != "toc":
            noise["toc"] += len(l.text)
            styles[k] = "toc"
    # website sections (CHG-025): a heading on the list and everything under it, up to the next heading
    skip_pats = page_noise(regulator)
    sections: List[Section] = [Section("", [], 0, "")]
    stack: List[Tuple[int, str]] = []
    body: List[str] = []
    dropping = False
    levels = sorted({s[0] for s in styles if isinstance(s, tuple)})
    rank = {lv: i + 1 for i, lv in enumerate(levels)}         # dense levels 1, 2, 3 ...

    def close():
        sections[-1].text = "\n".join(body)
        body.clear()

    for l, s in zip(lines, styles):
        if s == "toc":
            continue
        if isinstance(s, tuple):
            text = " ".join(l.text.split())
            if any(p.match(text) for p in skip_pats):
                noise["website"] += len(text)
                dropping = True
                continue
            dropping = False
            close()
            level = rank[s[0]]
            while stack and stack[-1][0] >= level:
                stack.pop()
            # a heading line that runs on into a sentence ('Article 1. The bank shall report …', '5 (1) An
            # agreement shall …') is a label and text: the label heads the section, the whole line stays its text
            runs_on = s[1] and len(text) > len(s[1]) + 3 and (len(text) > SHORT or RUNS_ON.search(text))
            heading = s[1] if runs_on else (text if len(text) <= SHORT else text[:SHORT])
            stack.append((level, heading))
            sections.append(Section(heading, [h for _, h in stack], level, ""))
            if runs_on:
                body.append(l.text)
            continue
        if dropping and len(l.text) < PROSE:
            noise["website"] += len(l.text)
            continue
        dropping = False              # a long paragraph is the document's own text, not a list of links
        if l.gap and body:
            body.append("")                         # a paragraph break: a blank line, as in the source
        body.append(l.text)
    close()
    sections = [s for s in sections if s.heading or s.text.strip()]
    return Outline(document=document, source=source, sections=sections, noise=dict(noise))


# OI-42: footnote containers (OSFI and other Canada.ca pages: <aside class="wb-fnote">; common CMS markup), and the
# "return to the text" links inside them
FOOTNOTE_BOX = re.compile(r"\b(?:wb-fnote|foot-?notes?|fn-?notes?|end-?notes?|doc-(?:foot|end)notes?)\b", re.I)
FOOTNOTE_BACK = re.compile(r"\b(?:fn-rtn|footnote-back(?:ref)?|fn-?back(?:ref)?|doc-backlink)\b", re.I)


def _is_footnote_box(tag) -> bool:
    marks = " ".join(tag.get("class", []) + [tag.get("id") or "", tag.get("role") or ""])
    return bool(FOOTNOTE_BOX.search(marks))


def from_html(document: str, html: str, regulator: str = "") -> Outline:
    """The page's sections. Its footnotes are kept as a "Footnotes" section at the end (OI-42); the parts that are
    never regulation text (navigation, sidebars, headers, footers, scripts) are dropped and counted as noise."""
    from bs4 import BeautifulSoup
    from processor.sections import with_footnotes
    soup = BeautifulSoup(html, "lxml")
    boxes = [t for t in soup.find_all(_is_footnote_box) if not any(_is_footnote_box(p) for p in t.parents)]
    notes = []
    for box in boxes:
        box.extract()
        for back in box.find_all(lambda t: FOOTNOTE_BACK.search(" ".join(t.get("class", []) + [t.get("role") or ""]))):
            back.decompose()
        inner = "".join(str(c) for c in box.children)              # its own tag may be one html_lines drops (aside)
        notes.append("\n".join(l.text for l in html_lines(inner)))
    noise = Counter()
    for t in soup.find_all(lambda x: x.name in DROP or _is_banner(x)):
        if not any(p.name in DROP or _is_banner(p) for p in t.parents):
            noise[t.name] += len(" ".join(t.get_text(" ").split()))
    out = outline(document, split_long(html_lines(str(soup))), "html", regulator)
    for k, v in noise.items():
        if v:
            out.noise[k] = out.noise.get(k, 0) + v
    return with_footnotes(out, notes)


def from_text(document: str, text: str, regulator: str = "") -> Outline:
    return outline(document, text_lines(text), "text", regulator)

import copy
import re
import unicodedata
from collections import Counter, defaultdict

import pymupdf
from reading.blocks import Block
from reading.rich import to_markdown

BOLD_FLAG = 16  # bit 4 in PyMuPDF span flags
SUPERSCRIPT_FLAG = 1
   

class ScannedPdf(ValueError):
    """Most pages are pictures without text: needs OCR (ocr_reader)."""


# a bullet drawn with a symbol font (Wingdings, Symbol) comes out as a private code (U+F0A7, U+F0B7 ...) that no
# browser can show and no list rule knows; other bullet marks too. At the start of a line they become '•'.
BULLET_GLYPH = re.compile(r"^(\**)\s*[\uf020-\uf0ff◦○■□➢►▶✓✔❖·∙⁃]\s*")


def bullet_glyph(text):
    return BULLET_GLYPH.sub(lambda m: m.group(1) + "• ", text, count=1)


def is_scanned(doc, min_chars=50):
    """Scanned if most pages have almost no extractable text."""
    text_pages = sum(1 for p in doc if len(p.get_text().strip()) >= min_chars)
    return text_pages / len(doc) < 0.5

def span_is_bold(span):
    return bool(span["flags"] & BOLD_FLAG) or "bold" in span["font"].lower()

def span_is_italic(span):
    font = span["font"].lower()
    return bool(span["flags"] & 2) or "italic" in font or "oblique" in font

def rich_text(spans):
    return to_markdown([(s["text"], span_is_bold(s), span_is_italic(s), s.get("link")) for s in spans])

def page_links(page):
    """Real links on the page: (rect, target). Web/email links keep their address,
    links to another page of the document become '#page=N'."""
    out = []
    for link in page.get_links():
        if link.get("uri"):
            out.append((link["from"], link["uri"]))
        elif link.get("kind") == pymupdf.LINK_GOTO and link.get("page", -1) >= 0:
            out.append((link["from"], f"#page={link['page'] + 1}"))
    return out

def attach_links(spans, links):
    for s in spans:
        x0, y0, x1, y1 = s["bbox"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        for rect, target in links:
            if rect.x0 - 1 <= cx <= rect.x1 + 1 and rect.y0 - 1 <= cy <= rect.y1 + 1:
                s["link"] = target
                break

def same_row(bbox_a, bbox_b, tol=2.0):
    """Two lines are on the same visual row if their tops are within tol points."""
    return abs(bbox_a[1] - bbox_b[1]) <= tol

LABEL = re.compile(r"^(?:[A-Za-z]{0,6}-?\d[\w.-]{0,10}|\(?[ivxlcdm]{1,6}[.)]|\(?[A-Za-z][.)]|\([A-Za-z]\)|\([ivxlcdm]{1,6}\))$", re.I)


def is_label(text):
    """A number or list label on its own: '1.1', 'OM-1.1.5', 'AM-01', '(ii)', 'a)', '(G)'."""
    return bool(LABEL.match(text.strip()))


def split_at_gaps(spans, min_gap=20):
    """Split one PDF line into parts where the text jumps right by a wide gap (table cells stored in one line)."""
    parts, last_x1 = [[]], None
    for s in spans:
        if not s["text"].strip():
            parts[-1].append(s)
            continue
        if last_x1 is not None and s["bbox"][0] - last_x1 >= min_gap:
            parts.append([])
        parts[-1].append(s)
        last_x1 = s["bbox"][2]
    return [p for p in parts if p]


def part_bbox(spans, line_bbox):
    real = [s["bbox"] for s in spans if s["text"].strip()] or [line_bbox]
    return (min(b[0] for b in real), line_bbox[1], max(b[2] for b in real), line_bbox[3])


def column_starts(text_blocks):
    """How many lines on the page start at each x (2pt buckets): at the left of a row, or after a
    wide gap. Table columns repeat the same x on several lines; wide gaps in justified text don't."""
    starts = Counter()
    for lines in text_blocks:
        prev = None
        for bbox, _ in lines:
            if prev is None or not same_row(prev, bbox) or bbox[0] - prev[2] >= 20:
                starts[round(bbox[0] / 2)] += 1
            prev = bbox
    return starts

def mark_shared_rows(blocks, row_tol=3, min_gap=20):
    rows = defaultdict(list)
    for b in blocks:
        if b.image is not None:
            continue
        rows[(b.page, round(b.y0 / row_tol))].append(b)
    for row in rows.values():
        row.sort(key=lambda b: b.x0)
        for left, right in zip(row, row[1:]):
            if left.column is not None and right.column is not None and left.column != right.column:
                continue                                   # two page columns side by side, not a table row
            gap = right.x0 - left.x1
            if gap >= min_gap and re.search(r"[A-Za-z]{2}", left.text) and not is_label(left.text):
                left.shares_row = right.shares_row = True

def mark_number_images(doc, blocks, max_w=60, max_gap=50, row_tol=6):
    """A small, text-shaped image just left of where a text row starts, on the same row,
    is a paragraph number drawn as a picture (some PDF exports do this). Flag that row."""
    by_page = {}
    for b in blocks:
        by_page.setdefault(b.page, []).append(b)
    for page_no, page_blocks in by_page.items():
        for im in doc[page_no - 1].get_image_info():
            x0, y0, x1, y1 = im["bbox"]
            w, h = x1 - x0, y1 - y0
            if w > max_w or w < 1.8 * h:
                continue                    
            row = [b for b in page_blocks
                   if b.image is None and abs(b.y0 - y0) <= row_tol and 0 <= b.x0 - x1 <= max_gap
                   and h <= 2 * max(b.y1 - b.y0, 1)]          
            if row:
                min(row, key=lambda b: b.x0).number_image = True


ARABIC_LETTER = re.compile(r"[ء-يٱ-ۓﭐ-﷿ﹰ-﻿]")
INDIC_DIGIT = "٠-٩۰-۹"                       # Arabic-Indic and Persian digits
INDIC_RUN = re.compile(f"[{INDIC_DIGIT}](?:[{INDIC_DIGIT}.]*[{INDIC_DIGIT}])?")
RTL_LEADING_PUNCT = re.compile(r"^([.:،؛!؟]+)\s*(?=\S)")
# The lam + hamza-alef ligature comes out in the wrong order ('اإلدارة' for 'الإدارة'). An alef followed by a
# hamza-alef never occurs in correct Arabic, so these three can be put back safely. (Plain lam-alef 'لا' -> 'ال'
# can't: 'ال' is also the article 'the'; that needs a text reader that handles the ligature.)
LAM_HAMZA = re.compile(r"ا([إأآ])ل")
# Hyphen numbering at the start of an Arabic line; text may open with rich-text markup, no space may follow the number.
RTL_HYPHEN_NUMBER = re.compile(rf"^([\[*_]*)(\d{{1,3}}(?:\s*-\s*\d{{1,3}})+)(?=\s|{ARABIC_LETTER.pattern})\s*([.:،؛]+\s*(?=\S))?")
# A whole line in display order: ')2( مادة' for 'مادة (2)'. Text in reading order never starts with a closing bracket.
RTL_VISUAL_LINE = re.compile(r"^\)[^()\s]*\(\s")


def fix_rtl(text):
    """Undo extraction effects on right-to-left (Arabic) lines:
    - a run of Arabic-Indic digits comes out reversed: '١٢.٣' as '٣.٢١', '١.١٠' as '٠١.١';
    - lam + hamza-alef comes out swapped: 'اإلدارة' for 'الإدارة';
    - the full stop / colon that ends the line comes out first: '.أ) تحديد' for 'أ) تحديد.';
    - a whole line comes out in display order, brackets mirrored: ')2( مادة' for 'مادة (2)'."""
    if not text or not (ARABIC_LETTER.search(text) or re.search(f"[{INDIC_DIGIT}]", text)):
        return text
    text = INDIC_RUN.sub(lambda m: m.group(0)[::-1], text)
    text = LAM_HAMZA.sub(r"ال\1", text)
    m = RTL_LEADING_PUNCT.match(text)
    if m and ARABIC_LETTER.search(text):
        text = text[m.end():] + m.group(1)
    if RTL_VISUAL_LINE.match(text) and ARABIC_LETTER.search(text):
        text = " ".join(reversed(text.split())).translate(str.maketrans("()", ")("))
    return text


def sibling_steps(numbers):
    """How many numbers follow the previous one of their depth by one: (2,1) then (2,2)."""
    last, steps = {}, 0
    for n in numbers:
        before = last.get(len(n))
        steps += bool(before and before[:-1] == n[:-1] and n[-1] == before[-1] + 1)
        last[len(n)] = n
    return steps


def fix_hyphen_numbers(blocks):
    """Arabic hyphen numbers: some PDFs store '1-2' as '2 - 1', others keep the order. One decision per document:
    keep the stored order only if it counts up better than the reversed one (a tie reverses, as most PDFs need)."""
    lines = [b for b in blocks if b.text and ARABIC_LETTER.search(b.text) and RTL_HYPHEN_NUMBER.match(b.text)]
    numbers = [tuple(map(int, re.findall(r"\d+", RTL_HYPHEN_NUMBER.match(b.text).group(2)))) for b in lines]
    keep = sibling_steps(numbers) > sibling_steps([n[::-1] for n in numbers])

    def clean(m, line):
        parts = re.findall(r"\d+", m.group(2))
        number = "-".join(parts if keep else parts[::-1])
        return f"{m.group(1)}{number} {line[m.end():].lstrip()}{(m.group(3) or '').strip()}"   # a stop after the number ends the line

    for b in lines:
        b.text = clean(RTL_HYPHEN_NUMBER.match(b.text), b.text)
        m = RTL_HYPHEN_NUMBER.match(b.rich or "")
        if m:
            b.rich = clean(m, b.rich)


def repair_arabic(text):
    """Swapped lam-alef pairs and split words in Arabic lines, checked against our Arabic word list
    (arabic_lexicon.py); unchanged when there is no list yet or the line has no Arabic."""
    if not text or not ARABIC_LETTER.search(text):
        return text
    from core.arabic_lexicon import repair
    return repair(text)


def column_layout(page, text_blocks, min_share=0.25, max_spanning=0.2, min_width=0.3, top_tol=0.05):
    """Two-column page (text flows down the left column, then the right): most text sits in blocks entirely
    left or entirely right of the middle, both sides carry a good share of it, the column blocks are wide
    (a narrow left 'column' is a label column of a table, not page layout) and both columns start at the
    same height. A right column that starts lower is a side-by-side layout (requirement left, its
    explanation right, as in the BaFin circulars): there the rows belong together, so it is not reordered.
    Returns {block index: 0 left / 1 right / None spanning}, or None."""
    width = page.rect.width
    mid = width / 2
    side, chars = {}, {0: 0, 1: 0, None: 0}
    widths = {0: [], 1: []}
    for i, b in enumerate(text_blocks):
        x0, _, x1, _ = b["bbox"]
        n = sum(len(s["text"].strip()) for line in b["lines"] for s in line["spans"])
        col = 0 if x1 <= mid + 10 else 1 if x0 >= mid - 10 else None
        side[i] = col
        chars[col] += n
        if col is not None:
            widths[col].append(x1 - x0)
    total = sum(chars.values()) or 1
    if chars[0] < min_share * total or chars[1] < min_share * total or chars[None] > max_spanning * total:
        return None
    if any(not w or max(w) < min_width * width for w in widths.values()):
        return None
    tops = {c: min(b["bbox"][1] for i, b in enumerate(text_blocks) if side[i] == c) for c in (0, 1)}
    if abs(tops[0] - tops[1]) > top_tol * page.rect.height:
        return None
    return side


WHITE = 0xFFFFFF


def dark_areas(page):
    """Filled shapes dark enough for white text to be readable on them (table header bands ...)."""
    out = []
    for d in page.get_drawings():
        fill = d.get("fill")
        if fill and len(fill) >= 3 and (0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]) < 0.6:
            out.append(d["rect"])
    return out


def invisible(span, dark_fills):
    """White text on a white page (not on a dark fill): nobody can see it, e.g. a hidden 'Definition'
    typed into an empty-looking table header cell."""
    if span["color"] != WHITE or not span["text"].strip():
        return False
    box = pymupdf.Rect(span["bbox"])
    center = pymupdf.Point((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2)
    return not any(r.contains(center) for r in dark_fills)


def read_pdf(path):
    doc = pymupdf.open(path)
    if is_scanned(doc):
        raise ScannedPdf(f"{path} looks scanned, needs OCR")

    toc = doc.get_toc()  
    blocks, order = [], 0

    for page in doc:
        data = page.get_text("dict", sort=True)
        dark_fills = dark_areas(page)
        links = page_links(page)
        raw_blocks = [b for b in data["blocks"] if b["type"] == 0]
        sides = column_layout(page, raw_blocks)
        block_column = [None] * len(raw_blocks)
        if sides:
            # read the left column top to bottom, then the right one; full-width blocks above / below stay there
            top = min(b["bbox"][1] for i, b in enumerate(raw_blocks) if sides[i] is not None)
            zone = lambda i: 1 if sides[i] is not None else 0 if raw_blocks[i]["bbox"][3] <= top + 5 else 2
            ordering = sorted(range(len(raw_blocks)),
                              key=lambda i: (zone(i), sides[i] or 0, raw_blocks[i]["bbox"][1]))
            raw_blocks = [raw_blocks[i] for i in ordering]
            block_column = [sides[i] for i in ordering]
        text_blocks = []
        for b in raw_blocks:
            lines = []
            for line in b["lines"]:
                visible = [s for s in line["spans"] if not s["flags"] & SUPERSCRIPT_FLAG
                           and not invisible(s, dark_fills)]
                if links:
                    attach_links(visible, links)
                for part in split_at_gaps(visible):
                    if any(s["text"].strip() for s in part):
                        lines.append((part_bbox(part, line["bbox"]), part))
            text_blocks.append(lines)
        columns = column_starts(text_blocks)

        for lines, column in zip(text_blocks, block_column):
            rows = []
            for bbox, visible in lines:
                gap = bbox[0] - rows[-1][0][2] if rows else 0
                left_text = "".join(s["text"] for s in rows[-1][1]) if rows else ""
                if rows and same_row(rows[-1][0], bbox) and (gap < 20 or columns[round(bbox[0] / 2)] < 3
                                                              or is_label(left_text)):
                    x0, y0, x1, y1 = rows[-1][0]
                    rows[-1][0] = (min(x0, bbox[0]), min(y0, bbox[1]), max(x1, bbox[2]), max(y1, bbox[3]))
                    rows[-1][1].append({"text": " ", "flags": 0, "size": 0, "font": ""})
                    rows[-1][1].extend(visible)
                else:
                    rows.append([bbox, list(visible)])

            # one Block per visual row
            for bbox, spans in rows:
                text = bullet_glyph(repair_arabic(fix_rtl(" ".join("".join(s["text"] for s in spans).split()))))
                real = [s for s in spans if s["text"].strip()]
                blocks.append(Block(
                    text=text,
                    page=page.number + 1,
                    order=order,
                    font_size=round(max(s["size"] for s in real), 1),
                    is_bold=all(span_is_bold(s) for s in real),
                    x0=round(bbox[0], 1),
                    y0=round(bbox[1], 1),
                    x1=round(bbox[2], 1),
                    y1=round(bbox[3], 1),
                    rich=bullet_glyph(repair_arabic(fix_rtl(rich_text(spans)))),
                    column=column,
                ))
                order += 1

    blocks = insert_figures(doc, blocks)
    mark_number_images(doc, blocks)
    mark_shared_rows(blocks)
    mark_ruled_tables(doc, blocks)
    blocks = mark_drawn_figures(doc, blocks)
    fix_hyphen_numbers(blocks)
    return blocks, toc


def _contains(outer, inner, tol=1):
    return (outer[0] - tol <= inner[0] and outer[1] - tol <= inner[1]
            and outer[2] + tol >= inner[2] and outer[3] + tol >= inner[3] and outer != inner)


def table_grids(page):
    """Cell grids of the ruled tables on a page: [[(row, col, rect)]].
    - PyMuPDF find_tables (2+ columns). A 'cell' that encloses other cells is a frame drawn around the
      table (page border box), not a cell: dropped, and the columns renumbered from 0.
    - One-column boxes (find_tables never returns them): see one_column_grids."""
    grids = []
    try:
        found = page.find_tables(strategy="lines").tables
    except Exception:                          # odd drawings: just no ruled tables found this way
        found = []
    for table in found:
        cells = [(r, c, tuple(rect)) for r, row in enumerate(table.rows) for c, rect in enumerate(row.cells) if rect]
        cells = [cell for cell in cells if not any(_contains(cell[2], other[2]) for other in cells)]
        cols = sorted({c for _, c, _ in cells})
        if len(cols) >= 2:
            grids.append([(r, cols.index(c), rect) for r, c, rect in cells])
    # a one-column box inside a table found above is one of its columns (Word draws each cell's borders
    # separately, so the box looks closed on its own)
    taken = [tuple(t.bbox) for t in found]
    singles = [g for g in one_column_grids(page)
               if not any(_contains(area, (g[0][2][0], g[0][2][1], g[-1][2][2], g[-1][2][3]), tol=3) for area in taken)]
    drawn = taken + [(g[0][2][0], g[0][2][1], g[-1][2][2], g[-1][2][3]) for g in singles]
    return grids + singles + rule_grids(page, drawn)


class RuleGrid(list):
    """Cells of a table drawn with horizontal rules only; rule_grids has already checked it is a table."""


def _rules(page, thin=1.5, tol=2, joined=10):
    """Horizontal rules [(y, x0, x1)]: pieces at one height that touch count as one rule (Word draws each cell's own)."""
    pieces = []
    for d in page.get_drawings():
        for item in d["items"]:
            r = item[1] if item[0] == "re" else pymupdf.Rect(item[1], item[2]) if item[0] == "l" else None
            if r is not None and r.height <= thin and r.width >= 20:
                pieces.append(((r.y0 + r.y1) / 2, r.x0, r.x1))
    rules = []
    for y, x0, x1 in sorted(pieces):
        same = next((k for k in range(len(rules) - 1, -1, -1) if abs(rules[k][0] - y) <= tol and x0 <= rules[k][2] + joined), None)
        if same is None:
            rules.append([y, x0, x1])
        else:
            rules[same][2] = max(rules[same][2], x1)
    return rules


def _columns(rows, left, right, min_gap=8):
    """Column edges from the vertical strips empty in every row (rows: lists of word boxes). A single column gives two edges."""
    spans = sorted((w[0], w[2]) for row in rows for w in row)
    edges, reach = [left], spans[0][1]
    for x0, x1 in spans[1:]:
        if x0 - reach >= min_gap:
            edges.append((x0 + reach) / 2)
        reach = max(reach, x1)
    return edges + [right]


def rule_grids(page, taken, min_rows=3, min_width=120, extent_tol=6, max_cols=6, side_by_side=0.6):
    """Tables with horizontal rules and no vertical ones (a definitions table): find_tables needs lines both ways.
    Rows are the gaps between rules of the same width; columns are vertical strips empty in every row. Kept only when
    most rows hold text in 2+ columns and no column is mostly bare numbers (a numbered page layout)."""
    groups = []
    for rule in _rules(page):
        if rule[2] - rule[1] < min_width:
            continue
        group = next((g for g in groups if abs(g[0][1] - rule[1]) <= extent_tol and abs(g[0][2] - rule[2]) <= extent_tol), None)
        if group is None:
            groups.append([rule])
        else:
            group.append(rule)
    words = page.get_text("words")
    grids = []
    for group in groups:
        ys = [r[0] for r in group]
        left, right = min(r[1] for r in group), max(r[2] for r in group)
        area = pymupdf.Rect(left, ys[0], right, ys[-1])
        if any((area & pymupdf.Rect(t)).get_area() > 0.3 * area.get_area() for t in taken if area.intersects(pymupdf.Rect(t))):
            continue
        bands = []
        for top, bottom in zip(ys, ys[1:]):
            row = [w for w in words if top <= (w[1] + w[3]) / 2 <= bottom and left <= (w[0] + w[2]) / 2 <= right]
            if row:
                bands.append((top, bottom, row))
        if len(bands) < min_rows:
            continue
        edges = _columns([row for _, _, row in bands], left, right)
        cols = len(edges) - 1
        if not 2 <= cols <= max_cols:
            continue
        filled = [[" ".join(w[4] for w in row if edges[c] <= (w[0] + w[2]) / 2 <= edges[c + 1]) for c in range(cols)]
                  for _, _, row in bands]
        if sum(1 for row in filled if sum(1 for cell in row if cell) >= 2) < side_by_side * len(filled):
            continue
        bare = [sum(1 for row in filled if row[c] and not any(ch.isalpha() for ch in row[c])) for c in range(cols)]
        used = [sum(1 for row in filled if row[c]) for c in range(cols)]
        if any(n >= 0.5 * u for n, u in zip(bare, used) if u):
            continue
        grids.append(RuleGrid((r, c, (edges[c], top, edges[c + 1], bottom))
                              for r, (top, bottom, _) in enumerate(bands) for c in range(cols)))
    return grids


def one_column_grids(page, thin=1.5, tol=2):
    """Boxes of one column split into rows by ruled lines (v5.4 'PASSWORD EXAMPLES'): two vertical edges
    and at least three horizontal rules running from one to the other, nothing vertical in between.
    A box with only a top and a bottom rule is a callout, not a table."""
    verticals, horizontals = [], []
    for d in page.get_drawings():
        for item in d["items"]:
            if item[0] == "re":
                r = item[1]
            elif item[0] == "l":
                r = pymupdf.Rect(item[1], item[2])
            else:
                continue
            if r.width <= thin and r.height >= 4:
                verticals.append((round((r.x0 + r.x1) / 2), r.y0, r.y1))
            elif r.height <= thin and r.width >= 20:
                horizontals.append(((r.y0 + r.y1) / 2, r.x0, r.x1))
    # join touching pieces of the same vertical edge
    edges = defaultdict(list)
    for x, y0, y1 in sorted(verticals, key=lambda v: (v[0], v[1])):
        spans = edges[x]
        if spans and y0 <= spans[-1][1] + tol:
            spans[-1][1] = max(spans[-1][1], y1)
        else:
            spans.append([y0, y1])
    xs = sorted(edges)
    grids = []
    for i, left in enumerate(xs):
        for right in xs[i + 1:]:
            if right - left < 40:
                continue
            for y0, y1 in edges[left]:
                match = next(((a, b) for a, b in edges[right] if abs(a - y0) <= tol and abs(b - y1) <= tol), None)
                if match is None or y1 - y0 < 20:
                    continue
                if any(left + tol < x < right - tol and any(a < y1 - tol and b > y0 + tol for a, b in edges[x]) for x in xs):
                    continue                   # an edge in between: several columns (find_tables' job)
                inside = [(y, a, b) for y, a, b in horizontals
                          if a <= left + tol and b >= right - tol and y0 - tol <= y <= y1 + tol]
                if any(a < left - tol or b > right + tol for _, a, b in inside):
                    continue                   # rules run on past the box: one column of a wider grid
                rules = sorted({round(y) for y, _, _ in inside})
                ys = [y for k, y in enumerate(rules) if k == 0 or y - rules[k - 1] > tol]
                if len(ys) >= 3:
                    grids.append([(k, 0, (left, ys[k], right, ys[k + 1])) for k in range(len(ys) - 1)])
    return grids


def reading_order(words):
    """Word boxes of one line in reading order: from the right end when most of its letters read right to left."""
    kinds = [unicodedata.bidirectional(c) for w in words for c in w[4]]
    rtl = sum(k in ("R", "AL") for k in kinds) > sum(k == "L" for k in kinds)
    return sorted(words, key=lambda w: -w[0] if rtl else w[0])


def split_across_cells(page, rows_on_page, cells, blocks, tol=2):
    """A text row read across several cells of a ruled table ('Loss Event Type 1  Loss Event Type 2  Definition'
    as one line) is split at the cell borders, word by word, so each cell gets its own text. Changes `blocks`
    in place; returns the page's rows after the split and what was split, to undo it (unsplit) when the grid
    turns out not to be a table."""
    out, undo = [], []
    for b in rows_on_page:
        if b.table_id is not None or b.image is not None:
            out.append(b)
            continue
        cy = (b.y0 + b.y1) / 2
        crossed = [(c, rect) for _, c, rect in cells
                   if rect[1] - tol <= cy <= rect[3] + tol and min(b.x1, rect[2]) - max(b.x0, rect[0]) > 2]
        if len({c for c, _ in crossed}) < 2:
            out.append(b)
            continue
        # the PDF also holds invisible text (white, hidden): skip it. Letters in any order, as repairs can swap them
        visible = Counter("".join(sorted(x)) for x in b.text.split())
        boxes = page.get_text("words", clip=pymupdf.Rect(b.x0 - 1, b.y0 - 1, b.x1 + 1, b.y1 + 1))
        words = []
        for w in boxes:
            key = "".join(sorted(w[4]))
            if visible[key] > 0:
                visible[key] -= 1
                words.append(w)
        if sum(len(w[4]) for w in words) < 0.9 * len(b.text.replace(" ", "")):
            words = boxes                                # too much unmatched: never lose the line's words
        parts = defaultdict(list)
        for w in words:
            wx = (w[0] + w[2]) / 2
            col = next((c for c, rect in crossed if rect[0] - tol <= wx <= rect[2] + tol), None)
            if col is not None:
                parts[col].append(w)
        if len(parts) < 2:
            out.append(b)
            continue
        if len(parts) == 2:
            left = " ".join(w[4] for w in sorted(min(parts.values(), key=lambda ws: min(w[0] for w in ws)),
                                                 key=lambda w: w[0]))
            if re.fullmatch(r"\(?[A-Z]{0,6}-?\d+(?:[.\-]\d+)*[.)]?", left.strip()):
                out.append(b)                            # '9.3 | The only rules ...': a numbered line, not two cells
                continue
        pieces = []
        for col, ws in sorted(parts.items(), key=lambda kv: min(w[0] for w in kv[1])):
            text = bullet_glyph(repair_arabic(fix_rtl(" ".join(w[4] for w in reading_order(ws)))))
            piece = copy.copy(b)
            piece.text = text
            piece.rich = f"**{text}**" if b.is_bold else text
            piece.x0, piece.y0 = round(min(w[0] for w in ws), 1), round(min(w[1] for w in ws), 1)
            piece.x1, piece.y1 = round(max(w[2] for w in ws), 1), round(max(w[3] for w in ws), 1)
            pieces.append(piece)
        i = next(k for k, x in enumerate(blocks) if x is b)
        blocks[i:i + 1] = pieces
        out.extend(pieces)
        undo.append((b, pieces))
    return out, undo


def unsplit(blocks, undo):
    """Put back the lines split_across_cells cut, when their grid was not kept as a table (a ruled page layout:
    '6' and 'General' must stay one heading line)."""
    for original, pieces in undo:
        i = next(k for k, x in enumerate(blocks) if x is pieces[0])
        blocks[i:i + len(pieces)] = [original]


def _hex(rgb):
    return "#" + "".join(f"{round(v * 255):02X}" for v in rgb[:3])


def style_cells(page, members, cell_box):
    """Each cell's look, on its first block: fill colour (the cell's own filled shape, not a page background),
    text colour (when not black) and how many rows / columns its box spans. Stored as Block.cell_style."""
    fills = []
    for d in page.get_drawings():
        f = d.get("fill")
        if f and min(f[:3]) < 0.95:                       # white is no colour
            fills.append((d["rect"], f))
    by_cell = defaultdict(list)
    for b in members:
        by_cell[(b.row, b.col)].append(b)
    row_y = {}                                            # where each row's text sits / each column's
    for (r, c), bs in by_cell.items():
        row_y[r] = min(row_y.get(r, 1e9), min((x.y0 + x.y1) / 2 for x in bs))
    col_x = defaultdict(list)
    for (r, c), bs in by_cell.items():
        col_x[c].extend((x.x0 + x.x1) / 2 for x in bs)
    for (r, c), bs in by_cell.items():
        first = min(bs, key=lambda x: (x.y0, x.x0))
        box = cell_box.get(id(first))
        if box is None:
            continue
        box = pymupdf.Rect(box)
        style = {}
        centre = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
        own = [(rect, f) for rect, f in fills if rect.contains(pymupdf.Point(*centre))
               and 0.4 * box.get_area() <= rect.get_area() <= 1.6 * box.get_area()]
        if own:
            style["bg"] = _hex(min(own, key=lambda x: x[0].get_area())[1])
        for blk in page.get_text("dict", clip=box)["blocks"]:
            spans = [s for line in blk.get("lines", []) for s in line["spans"] if s["text"].strip()]
            if spans and spans[0]["color"] not in (0,):
                style["color"] = "#%06X" % spans[0]["color"]
            if spans:
                break
        rows = sum(1 for y in row_y.values() if box.y0 - 1 <= y <= box.y1 + 1)
        cols = sum(1 for xs in col_x.values() if any(box.x0 - 1 <= x <= box.x1 + 1 for x in xs))
        if rows > 1:
            style["rowspan"] = rows
        if cols > 1:
            style["colspan"] = cols
        if style:
            first.cell_style = style


def mark_ruled_tables(doc, blocks, min_cols=2):
    """Tables drawn with lines (cell borders), from table_grids. Each text row inside a cell gets
    table_id 'ruled<n>', row, col.
    - Rows follow the first column's cells: a label cell spans its whole row, so text beside it belongs
      to that row even when a stray line splits the cell next to it (v5.4 'Data').
    - Kept only when text sits side by side in at least half the rows; a ruled page layout (rulebook:
      paragraph number left, running text right) is not a table. One-column boxes need 2+ rows of text.
    - When every cell of the first row starts with a bold line (DO'S! / DONT'S above the lists),
      those lines become a header row of their own."""
    by_page = defaultdict(list)
    for b in blocks:
        if b.image is None and b.page is not None and b.x0 is not None:
            by_page[b.page].append(b)
    table_no = 0
    for page in doc:
        rows_on_page = by_page.get(page.number + 1)
        if not rows_on_page:
            continue
        for cells in table_grids(page):
            before = rows_on_page
            rows_on_page, undo = split_across_cells(page, rows_on_page, cells, blocks)
            label_cells = sorted((rect for _, c, rect in cells if c == 0), key=lambda rect: rect[1])
            members, cell_box = [], {}
            for b in rows_on_page:
                if b.table_id is not None:
                    continue
                cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
                hit = next(((r, c) for r, c, (x0, y0, x1, y1) in cells if x0 <= cx <= x1 and y0 <= cy <= y1), None)
                if hit is None:
                    continue
                cell_box[id(b)] = next(rect for r, c, rect in cells if (r, c) == hit)
                band = next((rect[1] for rect in label_cells if rect[1] <= cy <= rect[3]), None)
                members.append((b, band if band is not None else 10000.0 + hit[0], hit[1], hit[0]))
            if not members:
                unsplit(blocks, undo)
                rows_on_page = before
                continue
            # a first-column cell spanning several rows that hold text in two or more other columns is a merged
            # label ('Likelihood' down the side of a risk matrix), not a row: those rows stay apart
            row_top = {r: rect[1] for r, _, rect in cells}
            spanning = set()
            for band in {m[1] for m in members if m[1] < 10000.0}:
                rows_by_col = defaultdict(set)
                for b, bd, c, r in members:
                    if bd == band and c > 0:
                        rows_by_col[c].add(r)
                if sum(1 for rows in rows_by_col.values() if len(rows) >= 2) >= 2:
                    spanning.add(band)
            members = [(b, row_top[r] if band in spanning and c > 0 else band, c) for b, band, c, r in members]
            bands = sorted({band for _, band, _ in members})
            members = [(b, bands.index(band), c) for b, band, c in members]
            n_cols = len({c for _, _, c in members})
            n_rows = len(bands)
            if isinstance(cells, RuleGrid):
                keep = n_cols >= 2
            elif n_cols == 1:
                keep = not (n_rows < 2 or max(c for _, c, _ in cells) > 0)
            else:
                # side by side means separate lines of the page: two pieces of one line cut at a cell border
                # ('6' | 'General' on a ruled page layout) don't make a table
                # ('6' | 'General', '1.6' | 'the names of ...' on a ruled page layout) don't make a table: a row
                # counts when 2+ columns hold whole lines of their own, or one line runs across 3+ cells
                origin = {id(p): id(o) for o, pieces in undo for p in pieces}
                whole_cols, cut_cols = defaultdict(set), defaultdict(lambda: defaultdict(set))
                for b, r, c in members:
                    if id(b) in origin:
                        cut_cols[r][origin[id(b)]].add(c)
                    else:
                        whole_cols[r].add(c)
                rows = set(whole_cols) | set(cut_cols)
                keep = sum(1 for r in rows if len(whole_cols[r]) >= min_cols
                           or any(len(cs) >= 3 for cs in cut_cols[r].values())) >= n_rows / 2
            if not keep:                                 # not a table: the lines stay whole
                unsplit(blocks, undo)
                rows_on_page = before
                continue
            first_row = [m for m in members if m[1] == 0]
            firsts = {}
            for b, _, c in sorted(first_row, key=lambda m: m[0].y0):
                firsts.setdefault(c, b)
            header = (len(firsts) >= min_cols and all(b.is_bold for b in firsts.values())
                      and all(sum(1 for m in first_row if m[2] == c) > 1 for c in firsts))
            for b, r, c in members:
                b.table_id, b.col, b.shares_row = f"ruled{table_no}", c, False
                b.row = 0 if header and b is firsts.get(c) else r + (1 if header else 0)
            style_cells(page, [m[0] for m in members], cell_box)
            table_no += 1


def strong_fills(page, area):
    """Distinct strong (saturated) fill colours of the shapes inside `area`, and the share of `area` they cover.
    Grey and pale header shading don't count."""
    colours, covered = set(), 0.0
    for d in page.get_drawings():
        fill = d.get("fill")
        if not fill or not area.contains(d["rect"]):
            continue
        r, g, b = fill[:3]
        if max(r, g, b) - min(r, g, b) < 0.25:            # grey / white / black
            continue
        colours.add((round(r, 1), round(g, 1), round(b, 1)))
        covered += d["rect"].width * d["rect"].height
    return colours, covered / max(area.width * area.height, 1)


def colour_tables_as_figures(doc, blocks, min_colours=3, min_share=0.3, dpi=120):
    """A ruled table whose cells are filled in 3+ strong colours (a risk heat-map) says its message in colour:
    it is shown as a picture, its text kept as image_text (searchable, not shown)."""
    tables = defaultdict(list)
    for b in blocks:
        if b.table_id is not None and str(b.table_id).startswith("ruled"):
            tables[(b.page, b.table_id)].append(b)
    replace = {}
    for (page_no, _), cells in tables.items():
        if len({b.row for b in cells}) < 3 or len({b.col for b in cells}) < 3:
            continue                                      # a real grid, not two boxes of a chart
        page = doc[page_no - 1]
        area = pymupdf.Rect(min(b.x0 for b in cells), min(b.y0 for b in cells),
                            max(b.x1 for b in cells), max(b.y1 for b in cells))
        grid = next((t.bbox for t in page.find_tables(strategy="lines").tables
                     if pymupdf.Rect(t.bbox).intersects(area)), None)
        if grid is not None:
            area = pymupdf.Rect(grid) | area              # the whole grid, not just its text
        colours, share = strong_fills(page, area + (-2, -2, 2, 2))
        if len(colours) < min_colours or share < min_share:
            continue
        first = min(cells, key=lambda b: b.order)
        rows = defaultdict(list)
        for b in sorted(cells, key=lambda b: (b.row, b.col, b.y0)):
            rows[b.row].append(b.text)
        replace[id(first)] = Block(text="", page=page_no, order=first.order, x0=round(area.x0, 1),
                                   y0=round(area.y0, 1), x1=round(area.x1, 1), y1=round(area.y1, 1),
                                   image=page.get_pixmap(clip=area, dpi=dpi).tobytes("png"), image_ext="png",
                                   image_text="\n".join(" | ".join(t) for _, t in sorted(rows.items())))
        for b in cells:
            if b is not first:
                replace[id(b)] = None
    if not replace:
        return blocks
    out = [replace.get(id(b), b) for b in blocks]
    return [b for b in out if b is not None]


def join_side_by_side(rects, gap=40, max_h=60):
    """Short drawing groups next to each other on one line (the coloured boxes of a legend) as one group;
    big groups (a chart) stay as they are."""
    rects = sorted((pymupdf.Rect(r) for r in rects), key=lambda r: (r.y0, r.x0))
    out = []
    for r in rects:
        last = out[-1] if out else None
        if (last is not None and last.height < max_h and r.height < max_h
                and min(last.y1, r.y1) - max(last.y0, r.y0) > 0.5 * min(last.height, r.height)
                and -gap < r.x0 - last.x1 < gap):
            out[-1] = last | r
        else:
            out.append(r)
    return out


def mark_drawn_figures(doc, blocks, min_w=120, min_h=60, min_shapes=6, max_words=6, dpi=120):
    """Diagrams drawn with shapes and text (org charts, flow charts) rather than pasted as pictures: a cluster of
    drawings (PyMuPDF cluster_drawings) holding short labels becomes a figure, like an embedded picture. Its labels
    leave the body text (no fake headings or tables from 'Board of Directors' boxes) and are kept as image_text,
    searchable but not shown. Not a figure: a frame around the page, a ruled table (already marked), a bordered
    box of ordinary sentences."""
    out, by_page = [], defaultdict(list)
    for b in blocks:
        by_page[b.page].append(b)
    for page in doc:
        page_blocks = by_page.get(page.number + 1, [])
        try:
            clusters = page.cluster_drawings() if page.get_drawings() else []
        except Exception:
            clusters = []
        clusters = join_side_by_side(clusters)
        drawings = None
        for rect in clusters:
            if rect.width < min_w or rect.height < min_h:
                if rect.width < min_w or rect.height < 20 or len(strong_fills(page, rect)[0]) < 3:
                    continue                                 # small, unless a strip of coloured boxes (a legend)
            if rect.width > 0.9 * page.rect.width and rect.height > 0.8 * page.rect.height:
                continue                                     # page border
            drawings = drawings if drawings is not None else [d["rect"] for d in page.get_drawings()]
            if sum(1 for r in drawings if rect.contains(r)) < min_shapes:
                continue
            inside = [b for b in page_blocks if b.image is None and b.x0 is not None
                      and rect.contains(pymupdf.Point((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2))]
            ruled = [b for b in inside if b.table_id is not None and str(b.table_id).startswith("ruled")]
            if len(inside) < 2:
                continue
            if ruled:
                # a real table fills its drawing; a few boxes of a chart read as 'tables' cover only part of it
                grid = pymupdf.Rect(min(b.x0 for b in ruled), min(b.y0 for b in ruled),
                                    max(b.x1 for b in ruled), max(b.y1 for b in ruled))
                if len({b.table_id for b in ruled}) == 1 and grid.width * grid.height >= 0.6 * rect.width * rect.height:
                    continue
            words = [len(b.text.split()) for b in inside]
            if sum(words) / len(words) > max_words or max(len(b.text) for b in inside) > 80:
                continue                                     # sentences: a bordered text box, not a diagram
            png = page.get_pixmap(clip=rect, dpi=dpi).tobytes("png")
            first = min(inside, key=lambda b: b.order)
            figure = Block(text="", page=page.number + 1, order=first.order, x0=round(rect.x0, 1),
                           y0=round(rect.y0, 1), x1=round(rect.x1, 1), y1=round(rect.y1, 1), image=png,
                           image_ext="png",
                           image_text="\n".join(b.text for b in sorted(inside, key=lambda b: (b.y0, b.x0))))
            gone = {id(b) for b in inside}
            page_blocks = [figure if b is first else b for b in page_blocks if id(b) not in gone or b is first]
        out.extend(page_blocks)
    for i, b in enumerate(out):
        b.order = i
    return out


def insert_figures(doc, blocks, min_w=40, min_h=30, dpi=120):
    """Images big enough to be figures (forms, charts, screenshots) become Blocks with the picture,
    placed in reading order before the first text row below them. Small icons, bullets and
    picture-numbers are left out; repeated logos are removed later by cleaning."""
    by_page = defaultdict(list)
    for b in blocks:
        by_page[b.page].append(b)
    out = []
    for page in doc:
        page_no = page.number + 1
        figures = []
        for im in page.get_image_info(hashes=True):
            x0, y0, x1, y1 = im["bbox"]
            if x1 - x0 < min_w or y1 - y0 < min_h:
                continue
            rect = pymupdf.Rect(x0, y0, x1, y1) & page.rect
            if rect.is_empty:
                continue
            png = page.get_pixmap(clip=rect, dpi=dpi).tobytes("png")
            figures.append(Block(text="", page=page_no, order=0, x0=round(x0, 1), y0=round(y0, 1),
                                 x1=round(x1, 1), y1=round(y1, 1), image=png, image_ext="png",
                                 image_key=im["digest"].hex() if im.get("digest") else None))
        page_blocks = by_page.get(page_no, [])
        for fig in sorted(figures, key=lambda f: f.y0):
            pos = next((i for i, b in enumerate(page_blocks) if b.image is None and b.y0 >= fig.y0), len(page_blocks))
            page_blocks.insert(pos, fig)
        out.extend(page_blocks)
    for i, b in enumerate(out):
        b.order = i
    return out

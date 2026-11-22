import re
from dataclasses import dataclass, field
from typing import Optional

BULLETS = "-–•▪●"


@dataclass
class Item:
    id: str                          
    label: str
    level: int
    text: str
    parent_item_id: Optional[str]
    blocks: list = field(default_factory=list)    # every Block.order in this clause, incl. its items
    x0: Optional[float] = None
    rich: str = ""


@dataclass
class Clause:
    id: str
    heading: Optional[str]
    level: int
    parent_id: Optional[str]
    path: str                                     
    text: list = field(default_factory=list)      
    items: list = field(default_factory=list)
    children: list = field(default_factory=list)  
    blocks: list = field(default_factory=list)
    rich: list = field(default_factory=list)
    content: list = field(default_factory=list)   # reading order: ("text", i) / ("item", item id) / ("image", i)
    images: list = field(default_factory=list)    # (bytes, ext) of figures in this clause
    image_texts: list = field(default_factory=list)  # OCR text of each figure (None when none / a table)
    image_hidden: list = field(default_factory=list)
    table_styles: dict = field(default_factory=dict)  # text index of a table -> per-cell styles (rows of dicts)  # per figure: True when a table rebuilt from it is shown instead


def strip_label(text, label):
    """'SDM-01<tab>Ensure ...' -> 'Ensure ...';  '(b) text' / 'b. text' / 'ب- text' -> 'text'."""
    return re.sub(r"^\(?\s*" + re.escape(label) + r"\s*[.)\-–]?\s*", "", text, count=1)


def strip_label_rich(rich, label):
    """Same as strip_label, but the label may be wrapped in markdown: '**a)** text', '**a) text**'."""
    m = re.match(r"^(\*{0,3})\(?\s*" + re.escape(label) + r"\s*[.)\-–]?(\*{0,3})\s*", rich)
    if not m:
        return rich
    opening, closing = m.groups()
    rest = rich[m.end():]
    return rest if opening == closing else opening + rest


def build_tree(blocks):
    """ headings -> clause tree; body text and items attached to the current clause."""
    clauses = []
    stack = []                 
    item_stack = []           
    list_no = 1    
    bullet_count={}            

    table = {"id": None, "cells": {}, "styles": {}, "clause": None}
    last_body = None

    def flush_table():
        if table["cells"]:
            plain, md, styles = table_markdown(table["cells"], table["styles"])
            table["clause"].text.append(plain)
            table["clause"].rich.append(md)
            table["clause"].content.append(("text", len(table["clause"].text) - 1))
            if styles:
                table["clause"].table_styles[len(table["clause"].text) - 1] = styles
        table.update(id=None, cells={}, styles={}, clause=None)

    def current():
        if not stack:          
            c = Clause(id="c0", heading=None, level=0, parent_id=None, path="(before first heading)")
            clauses.append(c)
            stack.append(c)
        return stack[-1]

    for b in blocks:
        if b.role == "noise":
            continue

        if b.image is not None or (b.image_text and not b.text):     # a picture, or SmartArt (its text, no picture)
            flush_table()
            last_body = None
            clause = current()
            clause.blocks.append(b.order)
            clause.images.append((b.image, b.image_ext))
            clause.image_texts.append(b.image_text)
            clause.image_hidden.append(b.image_hidden)
            clause.content.append(("image", len(clause.images) - 1))
            continue

        if b.table_id is not None and b.role is None:
            last_body = None
            if table["id"] != b.table_id:
                flush_table()
                table.update(id=b.table_id, clause=current())
            table["clause"].blocks.append(b.order)
            table["cells"].setdefault((b.row, b.col), []).append(b.rich or b.text)
            if b.cell_style and (b.row, b.col) not in table["styles"]:
                table["styles"][(b.row, b.col)] = b.cell_style
            continue
        flush_table()

        if b.role == "heading":
            while stack and (stack[-1].level >= b.level or stack[-1].heading is None):   # c0 is never a parent
                stack.pop()
            parent = stack[-1] if stack else None
            heading, own_text, own_rich = b.text, "", ""
            if b.level_source == "paragraph":                  # '1.1 The council holds ...'
                heading, _, own_text = b.text.partition(" ")   # -> heading '1.1', text 'The council ...'
                own_rich = (b.rich or b.text).partition(" ")[2]
            elif b.level_source == "image_number":             # number was a picture in the PDF
                heading, own_text, own_rich = b.number, b.text, b.rich or b.text

            c = Clause(
                id=f"c{len(clauses) + 1}",
                heading=heading,
                level=b.level,
                parent_id=parent.id if parent else None,
                path=(parent.path + " > " if parent else "") + heading,
                blocks=[b.order],
            )
            last_body = None
            if own_text.strip():
                c.text.append(own_text.strip())
                c.rich.append(own_rich.strip() or own_text.strip())
                c.content.append(("text", 0))
                last_body = b
            if parent:
                parent.children.append(c.id)
            clauses.append(c)
            stack.append(c)
            item_stack, list_no = [], 1
            continue

        clause = current()
        clause.blocks.append(b.order)

        if b.role == "item":
            while item_stack and item_stack[-1].level >= b.item_level:  
                item_stack.pop()
            parent_item = item_stack[-1] if item_stack else None
            label = b.item_label
            if label in BULLETS:
                key = (clause.id, list_no, parent_item.id if parent_item else None)
                bullet_count[key] = bullet_count.get(key, 0) + 1
                label = f"•{bullet_count[key]}"
            if parent_item:
                item_id = parent_item.id + "/" + label
            else:
                item_id = top_level_id(label, list_no)
                if any(it.id == item_id for it in clause.items):   
                    list_no += 1
                    item_id = top_level_id(label, list_no)
            item = Item(
                id=item_id,
                label=label,
                level=b.item_level,
                text=strip_label(b.text, b.item_label),
                parent_item_id=parent_item.id if parent_item else None,
                blocks=[b.order],
                x0=b.x0,
                rich=strip_label_rich(b.rich or b.text, b.item_label),
            )
            clause.items.append(item)
            item_stack.append(item)
            if parent_item is None:
                clause.content.append(("item", item.id))
            last_body = None
        elif item_stack and is_continuation(b, item_stack[-1]):
            item = item_stack[-1]                            
            item.text = (item.text + " " + b.text).strip()
            item.rich = (item.rich + " " + (b.rich or b.text)).strip()
            item.blocks.append(b.order)
            last_body = None
        elif last_body is not None and same_paragraph(last_body, b):
            clause.text[-1] = join_lines(clause.text[-1], b.text)
            clause.rich[-1] = join_lines(clause.rich[-1], b.rich or b.text)
            last_body = b
        else:
            clause.text.append(b.text)
            clause.rich.append(b.rich or b.text)
            clause.content.append(("text", len(clause.text) - 1))
            last_body = b                       

    flush_table()
    return clauses


def merge_split_columns(grid, styles=None):
    """Double cell borders make the table reader see extra column edges: 'Areas' in one column and the area
    names in the next, never both in the same row. Neighbouring columns that never both have text in a row are
    one column; columns empty in every row go."""
    styles = styles or [[{} for _ in row] for row in grid]
    cols = [list(c) for c in zip(*grid)]
    scols = [list(c) for c in zip(*styles)]
    keep = [i for i, c in enumerate(cols) if any(v.strip() for v in c)] or [0]
    cols, scols = [cols[i] for i in keep], [scols[i] for i in keep]
    merged = False
    j = 0
    while j < len(cols) - 1:
        a, b = cols[j], cols[j + 1]
        if not any(x.strip() and y.strip() for x, y in zip(a, b)):
            cols[j] = [x if x.strip() else y for x, y in zip(a, b)]
            scols[j] = [s if x.strip() else t for x, s, t in zip(a, scols[j], scols[j + 1])]
            del cols[j + 1], scols[j + 1]
            merged = True
        else:
            j += 1
    if merged or len(keep) < len(grid[0]):            # column spans no longer fit the new columns
        scols = [[{k: v for k, v in s.items() if k != "colspan"} for s in col] for col in scols]
    return [list(r) for r in zip(*cols)], [list(r) for r in zip(*scols)]


def table_markdown(cells, cell_styles=None):
    """{(row, col): [lines]} -> (plain text, markdown table). Lines in a cell are joined with spaces,
    except bullets/labels, which start a new line (<br>). First row is the header if all its cells are bold."""
    n_rows = max(r for r, _ in cells) + 1
    n_cols = max(c for _, c in cells) + 1

    def cell(r, c):
        out = ""
        for line in cells.get((r, c), []):
            starts_point = re.match(r"^(\*{0,3})([•·\-–▪●✓]|\(?[a-z0-9ivx]{1,4}[.)])\s", line)
            out += ("<br>" if out and starts_point else " " if out else "") + line
        return out.replace("|", "\\|")

    grid = [[cell(r, c) for c in range(n_cols)] for r in range(n_rows)]
    styles = [[dict((cell_styles or {}).get((r, c)) or {}) for c in range(n_cols)] for r in range(n_rows)]
    grid, styles = merge_split_columns(grid, styles)
    n_cols = len(grid[0])
    header_bold = all(v.startswith("**") and v.endswith("**") for v in grid[0] if v) and any(grid[0])
    header, body = (grid[0], grid[1:]) if header_bold and n_rows > 1 else ([""] * n_cols, grid)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * n_cols]
    md += ["| " + " | ".join(row) + " |" for row in body]
    plain = "\n".join(" | ".join(" ".join(re.sub(r"\*+|<br>", " ", v).split()) for v in row) for row in grid)
    # styles in the same shape as the stored table: header row (when there is one), then the body rows
    styles = styles if any(s for row in styles for s in row) else None
    if styles is not None and not (header_bold and n_rows > 1):
        styles = [[{} for _ in range(n_cols)]] + styles   # no header row: an empty one keeps the shape
    return plain, "\n".join(md), styles


def same_paragraph(prev, b):
    """PDF: does line b continue the paragraph that line prev belongs to?
    Tight vertical gap, similar starting edge (left; right for Arabic), and prev doesn't end a lead-in; across a page break,
    prev must not end a sentence. DOCX blocks are whole paragraphs already."""
    if prev.page is None or b.page is None or prev.y0 is None or b.y0 is None:
        return False
    if prev.text.rstrip().endswith((":", ":-")) or b.text.lstrip()[:1] in "•·-–▪●✓":
        return False
    # lines of a paragraph share their starting edge: the left one, or the right one for Arabic (ragged left)
    rtl = len(re.findall(r"[؀-ۿ]", prev.text + b.text)) > 0.5 * len(re.findall(r"\w", prev.text + b.text))
    if (abs(b.x1 - prev.x1) if rtl and b.x1 is not None and prev.x1 is not None else abs(b.x0 - prev.x0)) > 40:
        return False
    if b.page == prev.page + 1:
        return not prev.text.rstrip().endswith((".", "!", "?", ";"))
    # a sentence ending on a clearly shorter line ends the paragraph (no extra space between paragraphs)
    if prev.text.rstrip().endswith((".", "!", "?", "؟", "。")) and prev.x1 is not None and b.x1 is not None             and (prev.x1 - prev.x0) < 0.75 * (b.x1 - b.x0):
        return False
    line_height = max(prev.y1 - prev.y0, 1)
    # boxes of Arabic lines are taller than the line spacing, so consecutive lines overlap a little
    return b.page == prev.page and -max(2, 0.4 * line_height) <= b.y0 - prev.y1 <= 0.6 * line_height


def join_lines(first, second):
    """Join two lines of one paragraph; a line ending in '-' (hyphenated word) joins without a space."""
    first, second = first.rstrip(), second.lstrip()
    sep = "" if first.endswith("-") else " "
    for mark in ("***", "**", "*"):
        if first.endswith(mark) and second.startswith(mark) and not first.endswith(mark + "*") \
                and not second.startswith(mark + "*"):
            return first[:-len(mark)] + sep + second[len(mark):]
    return first + sep + second


def top_level_id(label, list_no):
    """First list in a clause: 'a'. Later lists in the same clause: 'list2/a'."""
    return label if list_no == 1 else f"list{list_no}/{label}"


def is_continuation(b, item):
    """PDF: a line indented further right than the item's label is the item's next line.
    DOCX has no positions -> never a continuation (each item is one paragraph)."""
    return b.x0 is not None and item.x0 is not None and b.x0 > item.x0 + 1

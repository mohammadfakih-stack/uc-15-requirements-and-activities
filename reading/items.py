import re

ITEM_PATTERNS = [
    ("control", re.compile(r"^([A-Z]{2,5}-\d+)\s+")),                                # SDM-01
    ("roman",   re.compile(r"^\(?((?:x{0,3})(?:ix|iv|v?i{0,3}))[.)](?:\s+|$)")),     # i)  i.  (iv)
    ("letter",  re.compile(r"^\(?([a-z])[.)](?:\s+|$)")),                            # a)  a.  (b)
    ("upper",   re.compile(r"^\(?([A-Z])\)(?:\s+|$)")),                              # A)  (B)
    ("arabic",  re.compile(r"^\(?([ء-ي]ـ?)\s?[).\-–](?:\s+|$)")),      # أ)  (ب)  ج-  د.  هـ)
    ("digit",   re.compile(r"^\(?(\d{1,2})\)(?:\s+|$)")),                            # 1)  (2)  ١)  (٢)
    ("digit",   re.compile(r"^(\d{1,2})\s?[-–](?:\s+|$)")),                          # 1-  ٣-
    ("bullet",  re.compile(r"^([-–•▪●◦○■□➢►▶✓✔❖·∙⁃\uf020-\uf0ff])\s*(?=\S)")),           # - text, • text, ✓ text
]


def match_item(text, prev_letter):
    """Return (kind, label) if the line starts with an item label, else (None, None)."""
    for kind, pattern in ITEM_PATTERNS:
        m = pattern.match(text)
        if not m or not m.group(1):         
            continue
        label = m.group(1)
        if kind == "roman" and len(label) == 1 and prev_letter \
                and ord(label) == ord(prev_letter) + 1:
            return "letter", label
        return kind, label
    return None, None


INDENT_SLACK = 3.0      # points: labels of one level start within this of each other
RTL = re.compile(r"[\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufefe]")    # Hebrew, Arabic and their presentation forms


def mark_items(blocks):
    """Step 5: mark item lines and their level inside each clause.
    Level = order in which list styles appear in the clause (first style = level 1), except that a new style whose
    label sits clearly LEFT of an open style's latest label, on the same page and column, is placed above it, not
    below (fix 7, UC-15 OI-43): in Alberta's f13 a section's '(a)' items came first and its later '(2)' subsections,
    though further left, became sub-items of '(j)', so their own continuation lines were written after the item group.
    Same page only: left and right pages have different margins (US public laws). Left-to-right text only: an Arabic
    line's left edge depends on its length, not its indent. Word paragraphs (no position) keep the order rule."""
    styles_seen, prev_letter = [], None
    where = {}                                  # style -> (page, column, x0) of its latest label

    def left_of(style, b):
        page, column, x0 = where.get(style, (None, None, None))
        return x0 is not None and page == b.page and column == b.column and x0 > b.x0 + INDENT_SLACK

    for b in blocks:
        if b.role == "heading":
            styles_seen, prev_letter, where = [], None, {}
            continue
        if b.role is not None or b.table_id is not None:
            continue
        kind, label = match_item(b.text, prev_letter)
        if kind is None:
            continue
        if kind == "letter":
            prev_letter = label
        ltr = b.x0 is not None and b.page is not None and not RTL.search(b.text)
        if kind in styles_seen:
            styles_seen = styles_seen[:styles_seen.index(kind) + 1]
        else:
            at = len(styles_seen)
            if ltr:                             # fix 7
                while at > 0 and left_of(styles_seen[at - 1], b):
                    at -= 1
            styles_seen = styles_seen[:at] + [kind]       # the deeper styles close: they restart under the new one
        where[kind] = (b.page, b.column, b.x0) if ltr else (None, None, None)
        b.role = "item"
        b.item_level = len(styles_seen)
        b.item_label = label
    return blocks

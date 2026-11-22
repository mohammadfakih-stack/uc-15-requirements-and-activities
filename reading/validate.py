import re
from collections import Counter, defaultdict

HEADING_NUMBER = re.compile(r"^(\d+(?:\.\d+)*)\.?(?:\s|$)")      
ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x",
         "xi", "xii", "xiii", "xiv", "xv", "xvi", "xvii", "xviii", "xix", "xx"]


# Arabic list letters come in two orders: alphabetical (أ ب ت ث ...) and abjad (أ ب ج د هـ و ز ...).
ARABIC_ALPHABETICAL = "أبتثجحخدذرزسشصضطظعغفقكلمنهوي"
ARABIC_ABJAD = "أبجدهوزحطيكلمنسعفصقرشتثخذضظغ"


def label_values(label):
    """Possible positions of a label: 'c' -> {3}, 'iv' -> {4}, 'i' -> {1, 9} (roman or letter), 'SDM-07' -> {7},
    'ج' -> {3, 5} (abjad or alphabetical), '٣' -> {3}."""
    values = set()
    if label in ROMAN:
        values.add(ROMAN.index(label) + 1)
    letter = label.rstrip("ـ").replace("ا", "أ")       # 'هـ' -> 'ه'; plain alef counts as أ
    if len(letter) == 1 and letter in ARABIC_ALPHABETICAL:
        values.update(order.index(letter) + 1 for order in (ARABIC_ALPHABETICAL, ARABIC_ABJAD))
        return values
    if len(label) == 1 and label.isascii() and label.isalpha():
        values.add(ord(label.lower()) - ord("a") + 1)
    m = re.search(r"(\d+)$", label)
    if m and not values:
        values.add(int(m.group(1)))
    return values


def list_key(item):
    """Items are compared with siblings in the same list: same parent item, or same 'listN'."""
    if item.parent_item_id:
        return item.parent_item_id
    return item.id.split("/")[0] if item.id.startswith("list") else None


def check_item_order(clauses):
    """Items in the same list must count up: a, b, c / i, ii, iii / SDM-01, SDM-02."""
    issues = []
    for c in clauses:
        siblings = defaultdict(list)
        for it in c.items:
            siblings[list_key(it)].append(it)
        for group in siblings.values():
            for prev, cur in zip(group, group[1:]):
                a, b = label_values(prev.label), label_values(cur.label)
                if a and b and not any(y == x + 1 for x in a for y in b):
                    issues.append(("warning", c.id, f"item {cur.label} after {prev.label} in {c.heading!r}"))
    return issues


def check_coverage(blocks, clauses):
    """Every non-noise block must land in exactly one clause (as heading, text or item)."""
    issues = []
    used = Counter(o for c in clauses for o in c.blocks)    
    for b in blocks:
        if b.role == "noise":
            continue
        n = used.get(b.order, 0)
        if n == 0:
            issues.append(("error", None, f"lost text: {b.text[:60]!r}"))
        elif n > 1:
            issues.append(("error", None, f"text used {n} times: {b.text[:60]!r}"))
    return issues


def check_levels(clauses):
    """A child clause must be exactly one level below its parent; top clauses share one level."""
    issues = []
    by_id = {c.id: c for c in clauses}
    top_levels = {c.level for c in clauses if c.parent_id is None and c.heading is not None}
    if len(top_levels) > 1:
        issues.append(("error", None, f"top-level clauses at different levels: {sorted(top_levels)}"))
    for c in clauses:
        if c.parent_id and c.level != by_id[c.parent_id].level + 1:
            issues.append(("error", c.id, f"level skip: L{by_id[c.parent_id].level} -> L{c.level} at {c.heading!r}"))
    return issues


def check_heading_numbers(clauses):
    """If headings are numbered (1, 1.1, 1.1.1), siblings must count up by one."""
    issues = []
    siblings = defaultdict(list)
    for c in clauses:
        m = HEADING_NUMBER.match(c.heading or "")
        if m:
            siblings[c.parent_id].append((c, [int(x) for x in m.group(1).split(".")]))
    for group in siblings.values():
        for (prev, a), (cur, b) in zip(group, group[1:]):
            if len(a) != len(b) or a[:-1] != b[:-1] or b[-1] != a[-1] + 1:
                issues.append(("warning", cur.id, f"heading number {'.'.join(map(str, b))} after "
                                                  f"{'.'.join(map(str, a))}"))
    return issues


def check_empty(clauses):
    """A clause with no text, no items and no children usually means a wrong heading."""
    issues = []
    for c in clauses:
        has_text = any(t.strip() for t in c.text) or c.items or c.images
        if not has_text and not c.children:
            issues.append(("warning", c.id, f"empty clause {c.heading!r}"))
    return issues



def check_heading_style(blocks):
    """Headings of the same level should look the same (font size + bold)."""
    issues = []
    styles = defaultdict(Counter)
    for b in blocks:
        if b.role == "heading" and b.level_source not in ("paragraph", "image_number"):
            styles[b.level][(b.font_size, b.is_bold)] += 1
    for level, counts in styles.items():
        if len(counts) > 1:
            issues.append(("warning", None, f"L{level} headings have mixed styles: {dict(counts)}"))
    return issues

def check_has_headings(clauses):
    """A document with no headings at all ends up as one big clause -> structure not found."""
    if not any(c.heading for c in clauses):
        return [("error", None, "no headings found: whole document is one clause")]
    return []


CONTINUES = re.compile(r"(,|\b(and|or|but|the|a|an|of|to|for|with|that|which|in|on|by|as|including|such as))$", re.I)


def last_paragraph(c):
    """(plain, rich) of the clause's last content entry if it is a text paragraph, not a table."""
    if not c.content or c.content[-1][0] != "text":
        return None
    ref = c.content[-1][1]
    rich = (c.rich or c.text)[ref]
    return None if rich.startswith("|") else c.text[ref].rstrip()


def check_lead_ins(clauses):
    """A paragraph ending in ':' introduces a list or table; it must not be the last thing in its clause."""
    issues = []
    for c in clauses:
        text = last_paragraph(c)
        if text and not c.children and text.endswith((":", ":-")):
            issues.append(("warning", c.id, f"lead-in without its list/table in {c.heading!r}: ...{text[-50:]!r}"))
    return issues


def check_cut_sentences(clauses):
    """A clause whose last paragraph ends in ',' or a joining word ('and', 'the', ...) was probably cut
    by a wrong heading or page break: the sentence continues somewhere else."""
    issues = []
    for c in clauses:
        text = last_paragraph(c)
        if text and not c.children and CONTINUES.search(text):
            issues.append(("warning", c.id, f"clause ends mid-sentence in {c.heading!r}: ...{text[-50:]!r}"))
    return issues


def check_list_starts(clauses):
    """A list should start at its first label (a, i, 1, ...); starting at 'c' means it continues from elsewhere."""
    issues = []
    for c in clauses:
        firsts = {}
        for it in c.items:
            firsts.setdefault(list_key(it), it)
        for it in firsts.values():
            values = label_values(it.label)
            if values and 1 not in values and not it.label.startswith("•"):
                issues.append(("warning", c.id, f"list starts at {it.label!r} in {c.heading!r} "
                                                f"(continues from another clause?)"))
    return issues


def check_tables_whole(blocks, clauses):
    """All cells of one table must end up in the same clause."""
    clause_of = {o: c.id for c in clauses for o in c.blocks}
    spread = defaultdict(set)
    for b in blocks:
        if b.table_id is not None and b.order in clause_of:
            spread[b.table_id].add(clause_of[b.order])
    return [("warning", None, f"table {tid} split over clauses {sorted(cids)}")
            for tid, cids in spread.items() if len(cids) > 1]


def validate(blocks, clauses):
    """Step 7: returns a list of (severity, clause_id, message). Any 'error' -> doc fails."""
    return (check_coverage(blocks, clauses) + check_levels(clauses) + check_heading_numbers(clauses)
            + check_item_order(clauses) + check_empty(clauses) + check_heading_style(blocks) + check_has_headings(clauses)
            + check_lead_ins(clauses) + check_cut_sentences(clauses) + check_list_starts(clauses)
            + check_tables_whole(blocks, clauses))

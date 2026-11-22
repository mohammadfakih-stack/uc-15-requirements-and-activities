import re
from collections import Counter, defaultdict
from reading.items import match_item


PLAIN_NUMBER = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+\S")          # '3.2 Access' (bookmark matching)
# Structure keywords, highest rank first. A keyword heading ('Partie I', 'Chapitre 2', 'Section 4.1.1') gets its
# level from the keyword, not from the length of its number: 'Section 4.1.1' sits under 'Sous-chapitre 4.1'.
KEYWORD_RANKS = [
    r"part|partie|titre|teil|book|livre|الباب|الجزء|باب",
    r"chapter|chapitre|kapitel|الفصل|فصل",
    r"sous-chapitre|sub-chapter|subchapter",
    r"section|abschnitt|القسم",
    r"sous-section|sub-section|subsection|unterabschnitt",
    r"article|artikel|المادة|مادة",
]
NUMBER_KEYWORDS = "|".join(sorted("|".join(KEYWORD_RANKS).split("|"), key=len, reverse=True))   # longest first
ROMAN_NUMERAL = r"[IVXLC]{1,6}\b"
# Optional keyword ('Chapter 1', 'Partie II', 'الفصل ١') or code prefix ('OM-1.1') before the number.
# \d also matches Arabic-script digits (١٢٣), so the same rule works for Arabic numbering.
HEADING_NUMBER = re.compile(r"^(?:(?:" + NUMBER_KEYWORDS + r")\s+(\d+(?:\.\d+)*|" + ROMAN_NUMERAL + r")\.?(?:\s+\S|\s*$)"
                            r"|(\d{1,2}(?:\s?-\s?\d{1,3})+)\s+\S"                                     # '1-2-1 x'
                            r"|(?:[A-Z]{1,6}-)?(\d+(?:\.\d+)*)\.?\s+\S)", re.I)                       # '3.2 x'
KEYWORD = re.compile(r"^(" + NUMBER_KEYWORDS + r")\s+(?:\d|" + ROMAN_NUMERAL + ")", re.I)
ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def roman_to_int(s):
    total, prev = 0, 0
    for ch in reversed(s.upper()):
        v = ROMAN_VALUES[ch]
        total, prev = (total - v, prev) if v < prev else (total + v, v)
    return total


def keyword_rank(text):
    """'Sous-chapitre 4.1 ...' -> 3 (rank in KEYWORD_RANKS, 1 = highest); None without a structure keyword."""
    m = KEYWORD.match(text)
    if not m:
        return None
    word = m.group(1).lower()
    return next(i + 1 for i, alts in enumerate(KEYWORD_RANKS) if word in alts.split("|"))


def body_font_size(blocks):
    """Normal text size: the size most of the text is written in (counted in characters, not lines, so a
    short document with as many headings as paragraphs still gets the body size right)."""
    sizes = Counter()
    for b in blocks:
        if b.role is None and b.font_size is not None:
            sizes[b.font_size] += len(b.text)
    return sizes.most_common(1)[0][0] if sizes else None


def is_lead_in(text, min_words=5):
    """'The following are the key pillars of the digital strategy:' introduces what follows: not a heading.
    Short labels ('Scope:', 'Roles and responsibilities:') still can be."""
    t = (text or "").rstrip()
    if heading_number(t):                                # '9.3 The only rules ... are:' is a numbered heading
        return False
    return t.endswith((":", ":-", "：")) and len(t.split()) >= min_words


def looks_like_heading(b, body_size, max_len=100):
    """Sanity check: authors sometimes style body paragraphs as Heading 1."""
    if b.shares_row or b.table_id is not None:
        return False
    short = len(b.text) <= max_len
    no_full_stop = not b.text.rstrip().endswith(".")
    if is_lead_in(b.text) and b.outline_lvl is None:     # an explicit Word heading style wins over the guess
        return False
    stands_out = b.is_bold or (b.font_size is not None and body_size is not None
                               and b.font_size > body_size)
    return short and no_full_stop and stands_out


NATIVE_MAX_LEN = 200     # a Word heading style is a strong signal: long headings allowed (100 merged a 105-char heading)


def mark_native_headings(blocks):
    """DOCX step 3: Word heading levels (outline level) -> headings, if they pass the sanity check."""
    body_size = body_font_size(blocks)
    for b in blocks:
        if b.role is not None or b.outline_lvl is None:
            continue
        if looks_like_heading(b, body_size, NATIVE_MAX_LEN):
            b.role = "heading"
            b.level = b.outline_lvl + 1          
            b.level_source = "native"
    return blocks

def simplify(text):
    """Lowercase, letters/digits only: '1.6  Policies, Standards' -> '16policiesstandards'."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def heading_number(text):
    """'3.2 Access' -> '3.2'; 'Chapitre 1 – Objet' -> '1'; 'OM-1.1 Scope' -> '1.1'; '١.٢ النطاق' -> '١.٢';
    '1-2-1 text' (hyphen numbering, common in Saudi regulations) -> '1.2.1'."""
    m = HEADING_NUMBER.match(text)
    if not m:
        return None
    if m.group(2):
        return re.sub(r"\s?-\s?", ".", m.group(2))
    if m.group(1) and re.fullmatch(r"[IVXLC]+", m.group(1), re.I):
        return str(roman_to_int(m.group(1)))                 # 'Partie II' -> '2'
    return m.group(1) or m.group(3)


def same_heading(bookmark_title, line):
    """Bookmark title and page text can differ (spacing, wording).
    Numbered: compare the numbers. Unnumbered: compare simplified text.
    Strict numbers only here: with keywords, bookmark 'Part 1' would match the line '1 Introduction'."""
    plain = lambda t: (PLAIN_NUMBER.match(t) or [None, None])[1]
    n1, n2 = plain(bookmark_title), plain(line)
    if n1 or n2:
        return n1 == n2
    return simplify(bookmark_title) == simplify(line)


def mark_bookmark_headings(blocks, toc):
    """PDF step 3: find each bookmark's line on its page -> heading with the bookmark's level.
    Returns bookmark titles that couldn't be found in the text."""
    missing = []
    for level, title, page in toc:
        match = next((b for b in blocks
                      if b.role is None and b.table_id is None and b.page in (page, page + 1)
                      and same_heading(title, b.text)),
                     None)
        if match is None:
            missing.append(title)
            continue
        match.role = "heading"
        match.level = level
        match.level_source = "native"
    return missing


def mark_numbered_headings(blocks):
    """PDF step 4 (and step 5 without bookmarks): numbered lines that look like headings.
    Level = depth of the number: '1.' -> 1, '1.4' -> 2, '1.4.1' -> 3."""
    body_size = body_font_size(blocks)
    order = sorted(blocks, key=lambda x: x.order)
    found = []
    for i, b in enumerate(order):
        if b.role is not None:
            continue
        number = heading_number(b.text)
        if number and looks_like_heading(b, body_size):
            b.role = "heading"
            b.level = number.count(".") + 1
            b.level_source = "regex"
            join_wrapped_heading(b, order[i + 1:])          # a long heading wrapping onto a second line
            found.append(b)
    # keyword headings: level from the keyword's rank among the keywords this document uses
    ranks = sorted({keyword_rank(b.text) for b in found} - {None})
    for b in found:
        r = keyword_rank(b.text)
        if r is not None:
            b.level = ranks.index(r) + 1


def mark_style_headings(blocks):
    """PDF step 5 / DOCX step 4: no bookmarks, numbers or Word levels -> use how the text looks.
    Returns the heading styles found, biggest first (empty if this step didn't run)."""
    if any(b.role == "heading" for b in blocks):
        return []                                   
    body_size = body_font_size(blocks)
    candidates = [b for b in blocks
                  if b.role is None and looks_like_heading(b, body_size)
                  and match_item(b.text, None)[0] is None]
    if not candidates:
        return []

    # group candidate lines by how they look
    by_style = defaultdict(list)
    for b in candidates:
        by_style[(b.font_size, b.is_bold)].append(b)

    def spread(style):
        """How widely a style is used: pages (PDF) or number of lines (DOCX, no pages)."""
        lines = by_style[style]
        return len({b.page for b in lines}) if lines[0].page is not None else len(lines)

    # main heading style = used most widely; real content starts at its first use ...
    main = max(by_style, key=lambda s: (spread(s), s[0]))
    start = min(b.order for b in by_style[main])
    # ... or earlier, right after the last cover line: a chapter heading can come before the first section
    # heading. Cover lines are those whose style never appears again in the content (a one-off title).
    recurring = {s for s in by_style if any(b.order >= start for b in by_style[s])}
    cover = [b.order for s in by_style if s not in recurring for b in by_style[s] if b.order < start]
    start = min(start, (max(cover) + 1) if cover else min(b.order for s in recurring for b in by_style[s]))

    # styles that appear in the content, ranked: bigger first, bold before regular
    styles = [s for s in by_style if any(b.order >= start for b in by_style[s])]
    styles.sort(key=lambda s: (-(s[0] or 0), not s[1]))
    level_of = {s: i + 1 for i, s in enumerate(styles)}

    for s in styles:
        for b in by_style[s]:
            if b.order >= start:
                b.role = "heading"
                b.level = level_of[s]
                b.level_source = "font"
    return styles

def mark_numbered_paragraphs(blocks):
    """Numbered paragraphs ('1.1 The council holds ...') are sub-clauses when their number
    continues the document's numbering: '1.1' under heading '1', '1.2' after '1.1'.
    They fail the heading sanity check (long sentence), so they're found here instead."""
    last = {}
    top_seps = set()          # how promoted top-level paragraphs are numbered: '1-', '1.', '1)'
    candidates = [b for b in blocks if b.role in (None, "heading") and b.table_id is None]
    for i, b in enumerate(candidates):
        # a top-level numbered paragraph ('2- The bank ...', '10 - ...') continuing an already promoted series
        m = TOP_NUMBER.match(b.text)
        if (b.role is None and m and m.group(2) in top_seps and last.get(1)
                and int(m.group(1)) == last[1][0] + 1):
            b.role, b.level, b.level_source = "heading", 1, "paragraph"
            last = {1: (int(m.group(1)),)}
            continue
        number = heading_number(b.text)
        if number is None:
            continue
        num = tuple(int(x) for x in number.split("."))
        depth = len(num)
        if b.role is None:
            parent_ok = depth > 1 and last.get(depth - 1) == num[:-1]
            prev = last.get(depth)
            in_sequence = num[-1] == 1 or prev == num[:-1] + (num[-1] - 1,)
            if depth == 2 and not parent_ok and in_sequence:
                # '1.1' / '1-1' with no '1' heading yet: the nearest earlier paragraph numbered '1.' / '1-' /
                # '1)' is its parent ('1- The bank shall ...' followed by its sub-clauses '1-1', '1-2')
                parent = promote_parent(candidates, i, num[0])
                if parent is not None:
                    top_seps.add(TOP_NUMBER.match(parent.text).group(2))
                    last = {1: (num[0],)}
                    parent_ok = True
            if not (parent_ok and in_sequence):
                continue
            b.role = "heading"
            b.level = depth
            b.level_source = "paragraph"
        last[depth] = num
        for d in [d for d in last if d > depth]:
            del last[d]


def mark_big_headings(blocks, ratio=1.3):
    """Unnumbered section titles above numbered clauses ('Purpose', 'Policy statements' in 20 pt over '1-1 ...'
    clauses in 13 pt): lines clearly bigger than the body text and than every heading found so far, in a style
    used at least twice (a one-off cover title doesn't qualify). They become level 1; the headings that follow
    the first of them move one level down."""
    found = [b for b in blocks if b.role == "heading"]
    body_size = body_font_size(blocks)
    if not found or body_size is None:
        return
    top = max((b.font_size or 0) for b in found)

    def is_big(b):
        return (b.role is None and b.table_id is None and b.font_size and b.font_size >= ratio * body_size
                and b.font_size > top and len(b.text) <= 80 and heading_number(b.text) is None
                and re.search(r"[^\W\d_]{2}", b.text)                 # words, not a lone number
                and looks_like_heading(b, body_size) and match_item(b.text, None)[0] is None)

    order = sorted(blocks, key=lambda x: x.order)
    for i, b in enumerate(order):
        if is_big(b):
            join_wrapped_heading(b, order[i + 1:])    # a title wrapping onto two lines counts once
    big = [b for b in order if is_big(b)]
    # the style must recur through the document: on 2+ pages (PDF), or 2+ separate lines (Word, no pages);
    # several lines of one cover title on page 1 don't count
    spread = defaultdict(set)
    for b in big:
        spread[(b.font_size, bool(b.is_bold))].add(b.page if b.page is not None else b.order)
    big = [b for b in big if len(spread[(b.font_size, bool(b.is_bold))]) >= 2]
    if not big:
        return
    # they must split the numbered clauses into groups ('Part I: 1, 2, 3 / Part II: 4, 5'): when every numbered
    # clause falls under one of them, they are document titles (a cover title, the title above clause 1)
    numbered = [b for b in found if heading_number(b.text)]
    if numbered:
        starts = sorted(b.order for b in big)
        groups = {sum(1 for s in starts if s < n.order) for n in numbered}
        if len(groups - {0}) <= 1:
            return
    first = min(b.order for b in big)
    below = [b for b in found if b.order > first]
    if below and min(b.level for b in below) == 1:      # make room only if the clauses below use level 1
        for b in below:
            b.level += 1
    for b in big:
        b.role, b.level, b.level_source = "heading", 1, "big"


def add_missing_parents(blocks):
    """Numbered sections whose parent number has no heading ('OM-1.1', 'OM-1.2' but no 'OM-1'), when the contents
    page names that parent ('OM-1 General Requirements'): the contents entry becomes a heading right before the
    first of them, one level up. CBB rulebooks print chapter titles only in the contents."""
    from reading.blocks import Block

    def number(text):                                    # with its code: 'OM-1.1' and 'IC-1.1' are different
        n = heading_number(text)
        code = re.match(r"\s*([A-Z]{1,6}-)\d", text)
        return (code.group(1) if code else "") + n if n else None
    heads = sorted((b for b in blocks if b.role == "heading" and b.level), key=lambda b: b.order)
    numbers = {number(b.text) for b in heads}
    contents = {}
    for b in blocks:
        if b.noise_reason == "toc":
            n = number(b.text)
            if n and re.search(r"[^\W\d_]{3}", b.text.split(None, 1)[-1] if " " in b.text else ""):
                contents.setdefault(n, b.text)
    added = []
    for h in heads:
        n = number(h.text)
        if not n or "." not in n:
            continue
        parent = n.rsplit(".", 1)[0]
        if parent in numbers or parent not in contents:
            continue
        numbers.add(parent)
        title = re.sub(r"[\s.…_·]*\d*\s*$", "", contents[parent]).strip()          # no dot leader / page number
        if len(re.findall(r"[^\W\d_]", title)) < 3:
            continue                                     # only a number left ('1-'): no title to give it
        added.append(Block(text=title, page=h.page,
                           order=h.order - 0.5, role="heading",
                           # a one-part number ('OM-1') is top-level numbering; deeper ones sit just above their
                           # first child (normalize_levels makes the levels whole)
                           level=0.5 if "." not in parent else h.level - 0.5,
                           level_source="contents_parent", font_size=h.font_size, is_bold=True,
                           x0=h.x0, y0=h.y0, x1=h.x1, y1=h.y0))
    if added:
        blocks.extend(added)
        blocks.sort(key=lambda b: b.order)
        for i, b in enumerate(blocks):
            b.order = i
    return blocks


def nest_restarted_numbering(blocks):
    """'1.', '2.', '3.' ... starting again inside a dotted section ('5.3. Digital Strategy' then '1. Financial
    Inclusion', '2. Customer-Centric Innovation') are points of that section, one level below it. The run goes on
    while the numbers follow on (1, 2, 3 ...) and ends at the next dotted heading or a number that doesn't follow."""
    section, run = None, None                            # last dotted heading, last number in the run
    for b in sorted(blocks, key=lambda x: x.order):
        if b.role != "heading" or not b.level:
            continue
        n = heading_number(b.text)
        if n and "." in n:
            section, run = b, None
            continue
        if section is None or not n or not n.isdigit():
            if not n:
                section, run = None, None                # an unnumbered heading closes the section
            continue
        if (run is None and n == "1") or (run is not None and int(n) == run + 1):
            b.level, run = section.level + 1, int(n)
        else:
            section, run = None, None


def normalize_levels(blocks):
    """Close gaps in heading levels without changing the tree: each heading's level becomes its depth in the
    tree that the original levels build (parent = nearest earlier heading with a lower level). A '1-1' clause
    directly under a level-1 title becomes level 2, and its siblings '1-2', '1-3' too."""
    stack = []                                            # (original level, new level)
    for b in sorted(blocks, key=lambda x: x.order):
        if b.role != "heading" or not b.level:
            continue
        while stack and stack[-1][0] >= b.level:
            stack.pop()
        new = stack[-1][1] + 1 if stack else 1
        stack.append((b.level, new))
        b.level = new


TOP_NUMBER = re.compile(r"^\(?(\d{1,2})\s?([.\-)])\s+\S")       # '1. ', '1- ', '1) ' (top-level numbered paragraph)


def promote_parent(candidates, i, n, window=40):
    """The nearest earlier unassigned paragraph numbered n ('n.', 'n-', 'n)'), searching back no further than
    the previous heading; becomes a level-1 numbered paragraph, with its earlier siblings (1 to n-1, same style)."""
    for j in range(i - 1, max(0, i - window) - 1, -1):
        b = candidates[j]
        if b.role == "heading":
            return None
        m = TOP_NUMBER.match(b.text)
        if b.role is None and m and int(m.group(1)) == n:
            b.role, b.level, b.level_source = "heading", 1, "paragraph"
            for sibling in earlier_siblings(candidates[max(0, j - window):j], n - 1, m.group(2)):
                sibling.role, sibling.level, sibling.level_source = "heading", 1, "paragraph"
            return b
    return None


def earlier_siblings(before, n, sep):
    """Paragraphs numbered n, n-1 ... 1 going back ('8-' ... '1-' before a promoted '9-'); none unless the series is
    complete back to 1 with no heading in between."""
    found = []
    for b in reversed(before):
        if n == 0 or b.role == "heading":
            break
        m = TOP_NUMBER.match(b.text)
        if b.role is None and m and int(m.group(1)) == n and m.group(2) == sep:
            found.append(b)
            n -= 1
    return found if n == 0 else []

def mark_part_headings(blocks):
    """Unnumbered headings that start a new numbered part (appendices):
    at least as big as the level-1 numbered headings, and the numbering restarts at 1 right
    after them. They become level 1; the restarted numbering below them moves one level down."""
    numbered_l1 = [b for b in blocks if b.role == "heading" and b.level == 1 and heading_number(b.text)]
    if not numbered_l1:
        return
    l1_size = min(b.font_size or 0 for b in numbered_l1)
    body_size = body_font_size(blocks)

    order = sorted(blocks, key=lambda b: b.order)
    shift = 0
    numbering_seen = False                            
    for i, b in enumerate(order):
        if b.role == "heading":
            if b.level_source == "part":
                continue
            if heading_number(b.text):
                numbering_seen = True
                if shift:
                    b.level += shift
            continue
        if not numbering_seen:
            continue                                  # cover page lines come before any numbering
        if b.role is not None or heading_number(b.text) or not looks_like_heading(b, body_size):
            continue
        if (b.font_size or 0) < l1_size:
            continue
        nxt = next((x for x in order[i + 1:] if x.role == "heading" and heading_number(x.text)), None)
        if nxt is None or heading_number(nxt.text) != "1":
            continue                                  # numbering doesn't restart -> not a part heading
        b.role, b.level, b.level_source = "heading", 1, "part"
        shift = 1

def mark_image_numbered_paragraphs(blocks):
    """Rows flagged by mark_number_images become sub-clauses of the heading above them,
    numbered by position: the 1st under '4.4' is '4.4.1', the 2nd '4.4.2', ..."""
    parent, count = None, 0
    for b in sorted(blocks, key=lambda b: b.order):
        if b.role == "heading" and b.level_source != "image_number":
            parent, count = b, 0
            continue
        if b.role is not None or not b.number_image or parent is None:
            continue
        count += 1
        base = parent.text.split()[0] if parent.level_source == "paragraph" else heading_number(parent.text)
        b.role = "heading"
        b.level = parent.level + 1
        b.level_source = "image_number"
        b.number = f"{base}.{count}" if base else f"{count}"


def mark_title_heading(blocks):
    """The first heading is the document's title (not a clause) when it is unnumbered and has no
    content of its own before the next heading, and either
      A) the next heading has the same or a higher level (title, Purpose, Scope ... all level 1), or
      B) every other heading is deeper (a bigger title makes the whole document one clause):
         all other headings then move up one level.
    The title becomes front matter (noise 'title')."""
    order = [b for b in sorted(blocks, key=lambda b: b.order) if b.role != "noise"]
    headings = [b for b in order if b.role == "heading"]
    if len(headings) < 2:
        return
    first = headings[0]
    if heading_number(first.text) or first.level_source in ("paragraph", "image_number"):
        return
    after = order[order.index(first) + 1:]
    nxt = next(b for b in after if b.role == "heading")
    if any(b is not nxt for b in after[:after.index(nxt)]):
        return                                          # the first heading has its own content
    rest = headings[1:]
    if nxt.level <= first.level:
        first.role, first.noise_reason, first.level = "noise", "title", None
    elif all(h.level > first.level for h in rest):
        first.role, first.noise_reason, first.level = "noise", "title", None
        for h in rest:
            h.level -= 1


APPENDIX = re.compile(r"^(appendix|annex(?:ure|e)?|appendice|schedule|attachment|exhibit|anhang|anlage|ملحق|الملحق)"
                      r"\s+([A-Z]|\d{1,2}|[IVX]{1,5}|[ء-ي])(?=\W|$)", re.I)


def join_wrapped_heading(b, rest):
    """A heading that wraps onto a second line ('Appendix B - Virus, worm, ... email spoofing &' /
    'phishing explained'): the next line in the same font, directly below and not a heading itself,
    is added to the heading (and marked noise 'heading_wrap', its text now lives in the heading)."""
    nxt = next((x for x in rest if x.role != "noise" and x.text.strip()), None)
    if (nxt is None or nxt.role is not None or nxt.table_id is not None or nxt.page != b.page
            or b.y0 is None or nxt.y0 is None or APPENDIX.match(nxt.text) or heading_number(nxt.text)):
        return
    height = max(b.y1 - b.y0, 1)
    # lines of one heading line up on the left, on the right (Arabic) or around the middle (centred titles)
    aligned = min(abs(nxt.x0 - b.x0), abs(nxt.x1 - b.x1), abs((nxt.x0 + nxt.x1) - (b.x0 + b.x1)) / 2) <= 40
    if (nxt.font_size == b.font_size and bool(nxt.is_bold) == bool(b.is_bold) and aligned
            and -2 <= nxt.y0 - b.y1 <= 0.6 * height):
        b.text = f"{b.text} {nxt.text}"
        b.rich = f"{b.rich or b.text} {nxt.rich or nxt.text}" if b.rich else None
        nxt.role, nxt.noise_reason = "noise", "heading_wrap"


def mark_appendix_headings(blocks):
    """'Appendix A. Supplementary information', 'Annex 2 - Definitions', 'Schedule III': a short line that
    stands out (bold / bigger than body) and names an appendix, after the numbered headings started (so
    cover / contents lines can't trigger it). Two cases:
    - the numbering does not continue past it -> a new level-1 part (mark_part_headings needs restarted
      numbering, this doesn't);
    - the numbering continues ('Appendix B' banner, then 15.5 What is a virus? under section 15) -> a
      heading at the level of that next numbered heading, and the headings after it move one level down
      under it, until the next banner, a new part or another top-level number."""
    body_size = body_font_size(blocks)
    order = sorted(blocks, key=lambda x: x.order)
    last_number, inside = None, {}            # in-section banner -> top-level number it sits in
    for i, b in enumerate(order):
        if b.role == "heading":
            last_number = heading_number(b.text) or last_number
            continue
        if last_number is None or b.role is not None or not APPENDIX.match(b.text):
            continue
        if not looks_like_heading(b, body_size):
            continue
        join_wrapped_heading(b, order[i + 1:])
        nxt = next((x for x in order[i + 1:] if x.role == "heading" and heading_number(x.text)), None)
        top = last_number.split(".")[0]
        if nxt is not None and heading_number(nxt.text).split(".")[0] == top:
            b.role, b.level, b.level_source = "heading", nxt.level, "appendix"
            inside[id(b)] = top
        else:
            b.role, b.level, b.level_source = "heading", 1, "appendix"

    banner = None
    for b in order:
        if b.role != "heading":
            continue
        if id(b) in inside:
            banner = b
            continue
        number = heading_number(b.text)
        if banner is None:
            continue
        if b.level_source in ("part", "appendix") or (number and number.split(".")[0] != inside[id(banner)])                 or b.level < banner.level:
            banner = None
            continue
        b.level += 1

import re
from collections import defaultdict, Counter


def normalize(text):
    """Lowercase and replace digits with '#', so 'Page 3 of 35' and 'Page 4 of 35'
    (or page numbers '3' and '4') count as the same repeated line."""
    return re.sub(r"\d+", "#", text.strip().lower())


def mark(block, reason):
    block.role = "noise"
    block.noise_reason = reason


CLAUSE_NUMBER = re.compile(r"^\s*\d+(?:[.\-]\d+)+\.?\s+\S")      # '4.2.1 The bank ...': a clause, never a page header


def follows_pages(members):
    """Lines that differ only in their numbers are running lines only when each number stays the same, keeps step
    with the pages ('Page 4 of 9', a bare page number), or takes values that each repeat on several pages (the
    circular number in a footer changing at an annex): 'Article 5:', 'Article 10:', 'Article 15:' at the top of
    pages 4, 6 and 8 are headings, each said once, not a page header."""
    numbers = [[int(n) for n in re.findall(r"\d+", b.text)] for b in members]
    if len({len(n) for n in numbers}) != 1:
        return False
    for k in range(len(numbers[0])):
        values = Counter(n[k] for n in numbers)
        if (len(values) > 1 and len({n[k] - b.page for n, b in zip(numbers, members)}) > 1
                and min(values.values()) < 2):
            return False
    return True


def mark_running_lines(blocks, min_share=0.5, min_pages=3):
    """Running headers/footers/page numbers: the same text at the same height on many pages.
    PDF only: DOCX blocks have no page or position. Lines starting with a multi-level clause number are skipped:
    with digits ignored, '4.2.1 The bank shall ...' and '5.2.1 The bank shall ...' would look alike."""
    pdf_blocks = [b for b in blocks if b.page is not None and b.y0 is not None and b.image is None
                  and not CLAUSE_NUMBER.match(b.text)]
    if not pdf_blocks:
        return
    n_pages = len({b.page for b in pdf_blocks})

    groups = defaultdict(list)
    for b in pdf_blocks:
        groups[(normalize(b.text), round(b.y0))].append(b)

    for members in groups.values():
        pages = {b.page for b in members}
        if len(pages) >= min_pages and len(pages) >= min_share * n_pages and follows_pages(members):
            for b in members:
                mark(b, "running_line")

# dot leader + page number at the end; right-to-left contents lines come out with the number first
TOC_LINE = re.compile(r"(\.{4,}|…{2,})\s*\d+\s*$|^\s*\d+\s*(\.{4,}|…{2,})")
TOC_TITLE = re.compile(r"(table of )?contents|table des matières|sommaire|inhalt|inhaltsverzeichnis"
                       r"|المحتويات|فهرس المحتويات|جدول المحتويات|الفهرس", re.I)


def mark_toc(blocks):
    """Table of contents: lines ending in a dot leader and a page number,
    plus the 'Table of Contents' title on a page that has such lines."""
    toc_pages = set()
    for b in blocks:
        word_toc = (b.style_name or "").lower().startswith("toc ")      # Word contents entries: 'TOC 1', 'toc 2'
        if b.role is None and (TOC_LINE.search(b.text) or word_toc):
            mark(b, "toc")
            toc_pages.add(b.page)

    for b in blocks:
        if b.role is None and b.page in toc_pages and TOC_TITLE.fullmatch(b.text.strip(" .:")):
            mark(b, "toc")
    mark_plain_toc(blocks)


CONTENTS_ENTRY = re.compile(r"^\s*(?:[A-Z]{1,6}-)?[\dA-Z]+(?:[.\-]\d+)*\.?\s+\S")   # '3.1 Scope', 'OM-1 General'


def _toc_key(text):
    return re.sub(r"[^\w]+", " ", re.sub(r"^\s*\d+(?:[.\-]\d+)*\.?\s*", "", text)).strip().lower()


def mark_plain_toc(blocks, min_entries=3, min_share=0.5):
    """Contents pages without dot leaders or page numbers ('1' / 'Introduction' / '2' / 'Purpose ...'): on a page
    with a contents title, the lines that appear again later in the document are its entries; bare numbers
    between them go too. Needs at least `min_entries` such lines making up `min_share` of the page's lines."""
    pages = {}
    for b in blocks:
        if b.page is not None:
            pages.setdefault(b.page, []).append(b)
    def is_contents(page, lines):
        later = {_toc_key(b.text) for b in blocks if b.page is not None and b.page > page and b.text}
        entries = [b for b in lines if _toc_key(b.text) and _toc_key(b.text) in later]
        numbers = [b for b in lines if re.fullmatch(r"\s*\d+(?:[.\-]\d+)*\.?\s*", b.text)]
        return len(entries) >= min_entries and len(entries) + len(numbers) >= min_share * len(lines)

    for page in sorted(pages):
        page_blocks = pages[page]
        title = next((i for i, b in enumerate(page_blocks)
                      if b.role is None and TOC_TITLE.fullmatch(b.text.strip(" .:"))), None)
        if title is None:
            continue
        rest = [b for b in page_blocks[title + 1:] if b.role is None and b.text.strip()]
        if not is_contents(page, rest):
            continue
        # a contents page: the rest of it is contents too (entries worded a little differently from the heading
        # they point to, wrapped entry lines), except long lines of running text
        for b in [page_blocks[title]] + [b for b in rest if len(b.text) <= 150]:
            mark(b, "toc")
        # contents running on over the next pages, which have no title of their own
        nxt = page + 1
        while nxt in pages:
            lines = [b for b in pages[nxt] if b.role is None and b.text.strip()]
            # it must look like contents too: no running text, mostly numbered entries or short titles
            if (not lines or max(len(b.text) for b in lines) >= 100
                    or sum(len(b.text) for b in lines) / len(lines) > 60
                    or sum(1 for b in lines if CONTENTS_ENTRY.match(b.text) or len(b.text) <= 50) < 0.5 * len(lines)
                    or not is_contents(nxt, lines)):
                break
            for b in lines:
                if len(b.text) <= 150:
                    mark(b, "toc")
            nxt += 1

BLANK_BOOKMARK = re.compile(r"^\s*(blank\s+page|(this\s+)?page\s+(is\s+)?(intentionally\s+)?(left\s+)?blank)\s*$", re.I)
MAX_FRONT_SHARE = 0.5     # a cover never takes more than half the document


def mark_front_matter(blocks, toc):
    """Everything before the first bookmarked page (cover, title page) is front matter.
    Needs PDF bookmarks; without them nothing is marked. Bookmarks on blank pages (Alberta's
    "Blank Page") don't mark where content starts, and a 'cover' over half the document isn't one."""
    pages = [p for _, title, p in toc if p > 0 and not BLANK_BOOKMARK.match(title or "")]
    if not pages:
        return
    first = min(pages)
    total = max((b.page for b in blocks if b.page is not None), default=0)
    if total and first - 1 > MAX_FRONT_SHARE * total:
        return
    for b in blocks:
        if b.role is None and b.page is not None and b.page < first:
            mark(b, "front_matter")


METADATA = re.compile(
    r"^\(?\s*(last\s+(updated|revised|reviewed|modified)|updated|revised|effective(\s+date)?"
    r"|version|approved\s+(by|on)|approval\s+date|issue\s+date|date\s+of\s+issue"
    r"|mise\s+à\s+jour|date\s+d'effet|date\s+d'entrée\s+en\s+vigueur|approuvée?\s+par|date\s+d'approbation"
    r"|الإصدار|رقم\s+الإصدار|تاريخ\s+الإصدار|تاريخ\s+السريان|تاريخ\s+التحديث|تاريخ\s+الاعتماد)\b[^.]*\)?$",
    re.I)


SENTENCE_OPEN = re.compile(r"(?:,|[-–(]|\b(?:and|or|of|the|to|in|for|with|by|on|at|a|an|under|that))\s*$", re.I)


def mark_metadata(blocks, max_len=80):
    """Short standalone lines like '(Last Updated February 2026)', 'Version 2.1', 'Approved by: Board'.
    Fix 8 (UC-15's CHG-025 hand check): only a line that carries a date, a number or a colon, that doesn't start in
    lower case and that doesn't continue the line before it. The rule took wrapped body lines that start with these
    words ('Effective Death Penalty Act of 1996 ... to help', 'approved by the Attorney General, in consultation with
    the' in the US PATRIOT Act) and margin headings ('Effective date of rule' in the Canadian Payments Act)."""
    prev = None
    for b in blocks:
        text = (b.text or "").strip()
        if b.role is None and len(b.text) <= max_len and METADATA.match(b.text) \
                and re.search(r"\d|:", text) and not text[:1].islower() \
                and not (prev is not None and prev.page == b.page and SENTENCE_OPEN.search(prev.text or "")):
            mark(b, "metadata")
        if text and b.role != "noise":
            prev = b


def mark_docx_front_matter(blocks):
    """DOCX has no bookmarks: content starts at the first native heading.
    Before it, only short lines without a full stop (title, subtitle) are marked."""
    first = next((i for i, b in enumerate(blocks) if b.outline_lvl is not None), None)
    if first is None:
        return
    for b in blocks[:first]:
        if b.role is None and len(b.text) <= 120 and not b.text.rstrip().endswith("."):
            mark(b, "front_matter")


FOOTNOTE_START = re.compile(r"\s*[\d*†‡§]")  

def mark_footnotes(blocks):
    """PDF footnotes: the run of smaller than body lines at the bottom of a page,
    if at least one of them starts with a footnote number."""
    content = [b for b in blocks if b.role is None and b.font_size is not None]
    if not content:
        return
    body_size = Counter(b.font_size for b in content).most_common(1)[0][0]

    pages = defaultdict(list)
    for b in content:
        if b.page is not None and b.y0 is not None:
            pages[b.page].append(b)

    for page_blocks in pages.values():
        run = []
        for b in sorted(page_blocks, key=lambda b: b.y0, reverse=True):  
            if b.font_size >= body_size:
                break                      
            run.append(b)
        if any(FOOTNOTE_START.match(b.text) for b in run):
            for b in run:
                mark(b, "footnote")

PAGE_NUMBER = re.compile(r"^(page|p|صفحة)?\d{1,4}((of|/|\||-|من)\d{1,4})?\|?(page|صفحة)?$")


def mark_page_numbers(blocks, band=0.15):
    """Page-number lines in the top or bottom margin, even when they don't repeat at the same height (a last page
    of its own): '46 | Page', 'Page 3 of 10', 'P a g e 4', 'صفحة 5 من 9'. Spaces are ignored, so letter-spaced
    'P a g e' counts. Not elsewhere: a number alone on a line in the body can be a clause number or a year."""
    height = defaultdict(float)
    for b in blocks:
        if b.page is not None and b.y1 is not None:
            height[b.page] = max(height[b.page], b.y1)
    for b in blocks:
        if (b.role is None and b.page is not None and b.y0 is not None and b.table_id is None   # a cell isn't one
                and b.text and len(b.text) <= 30
                and PAGE_NUMBER.fullmatch(re.sub(r"\s+", "", b.text).lower())
                and (b.y0 < band * height[b.page] or b.y1 > (1 - band) * height[b.page])):   # in a margin
            mark(b, "page_number")


CLAUSE_START = re.compile(r"^\s*\(?\d+(?:[.\-]\d+)*[.)]?\s+\S")


def mark_empty_pages(blocks, band=0.15, max_chars=40):
    """A page whose text left after cleaning all sits in the top / bottom margins (a header or footer the
    repeated-line rules missed, on an otherwise empty page) is dropped: it must not become a clause of its own."""
    pages, height = defaultdict(list), defaultdict(float)
    for b in blocks:
        if b.page is not None:
            pages[b.page].append(b)
            if b.y1 is not None:
                height[b.page] = max(height[b.page], b.y1)
    for page, page_blocks in pages.items():
        left = [b for b in page_blocks if b.role is None]
        if not left or any(b.image is not None or b.y0 is None for b in left):
            continue
        h = max(height[page], 792)                       # at least a page tall: a short page isn't all margin
        if sum(len(b.text.strip()) for b in left) >= max_chars or any(CLAUSE_START.match(b.text) for b in left):
            continue                                     # real text, or a numbered heading alone on its page
        if all(b.y1 < band * h or b.y0 > (1 - band) * h for b in left):
            for b in left:
                mark(b, "empty_page")


def clean(blocks, toc=None):
    """mark noise blocks. Nothing is deleted (validation needs coverage)."""
    mark_running_lines(blocks)
    mark_margin_lines(blocks)
    mark_repeated_images(blocks)
    mark_toc(blocks)
    mark_metadata(blocks)
    mark_front_matter(blocks, toc or [])
    if all(b.page is None for b in blocks):      
        mark_docx_front_matter(blocks)
    mark_footnotes(blocks)
    mark_page_numbers(blocks)
    mark_empty_pages(blocks)
    mark_parallel_columns(blocks)
    return blocks


def mark_parallel_columns(blocks, min_share=0.5, gap=5, min_lines=5, min_chars=300):
    """Two columns of running text side by side on most pages (bilingual laws: English | French, Arabic | English).
    Different languages: the column not kept is marked 'translation' (UC108_PARALLEL_KEEP: 'en' = the English
    column when there is one, else the left; 'left'; 'right'; 'both' = keep both). Same language: read the left
    column, then the right. Without this the side-by-side lines look like a two-column table."""
    import os
    import unicodedata
    lines = [b for b in blocks if b.role is None and b.page is not None and b.x0 is not None and b.image is None
             and b.text.strip()]
    if not lines:
        return
    mid = (min(b.x0 for b in lines) + max(b.x1 for b in lines)) / 2
    side = lambda b: "left" if b.x1 <= mid + gap else "right" if b.x0 >= mid - gap else None
    pages = defaultdict(list)
    for b in lines:
        pages[b.page].append(b)
    two = set()
    for p, bs in pages.items():
        left = [b for b in bs if side(b) == "left"]
        right = [b for b in bs if side(b) == "right"]
        if (len(left) >= min_lines and len(right) >= min_lines and len(bs) - len(left) - len(right) <= 0.15 * len(bs)
                and sum(len(b.text) for b in left) >= min_chars and sum(len(b.text) for b in right) >= min_chars):
            two.add(p)
    if len(two) < max(2, min_share * len(pages)):
        return
    text = {s: unicodedata.normalize("NFKC", " ".join(b.text for b in lines if b.page in two and side(b) == s))[:20000]
            for s in ("left", "right")}
    from core.languages import guess
    lang = {s: guess(t)[0] for s, t in text.items()}
    keep = os.environ.get("UC108_PARALLEL_KEEP", "en")
    if lang["left"] != lang["right"] and keep != "both":
        if keep == "en":
            keep = "right" if lang["right"] == "en" and lang["left"] != "en" else "left"
        drop = "right" if keep == "left" else "left"
        for b in lines:
            if b.page in two and side(b) == drop:
                mark(b, "translation")
        # a ruled table holding both languages (NBR: each row a box, English | Arabic) is the page's layout grid,
        # not data: its kept-side lines are running text. A data table inside the kept column holds no translation.
        grids = {b.table_id for b in lines if b.noise_reason == "translation" and b.table_id is not None}
        for b in lines:
            if b.table_id in grids and b.noise_reason != "translation":
                b.table_id = b.row = b.col = None
        return
    # same language (or both kept): left column, then right column, on the two-column pages
    rank = {id(b): (0 if side(b) != "right" else 1) for b in lines if b.page in two}
    blocks.sort(key=lambda b: (b.page if b.page is not None else 0, rank.get(id(b), 0), b.order))
    for i, b in enumerate(blocks):
        b.order = i

def mark_margin_lines(blocks, min_pages=3, min_share=0.2, band=0.12):
    """Running headers/footers whose height shifts between page groups (e.g. appendix pages):
    the same text on many pages, always inside the top or bottom band of the page."""
    pdf_blocks = [b for b in blocks if b.page is not None and b.y0 is not None and b.image is None]
    if not pdf_blocks:
        return
    n_pages = len({b.page for b in pdf_blocks})
    height = max(b.y1 for b in pdf_blocks)         

    groups = defaultdict(list)
    for b in pdf_blocks:
        if b.role is None:
            if not CLAUSE_NUMBER.match(b.text):
                groups[normalize(b.text)].append(b)
    for members in groups.values():
        # only the copies inside the margin bands count (and get marked): the same words elsewhere, e.g.
        # 'Isle of Wight Council' as the cover title, must not stop the header from being recognised
        in_margin = [b for b in members if b.y0 < band * height or b.y1 > (1 - band) * height]
        pages = {b.page for b in in_margin}
        if len(pages) >= min_pages and len(pages) >= min_share * n_pages and follows_pages(in_margin):
            for b in in_margin:
                mark(b, "running_line")





def mark_repeated_images(blocks, min_pages=3):
    """The same picture on several pages is a logo or decoration (header/footer), not a figure."""
    pages = defaultdict(set)
    for b in blocks:
        if b.image is not None and b.image_key and b.page is not None:
            pages[b.image_key].add(b.page)
    for b in blocks:
        if b.image is not None and len(pages.get(b.image_key, ())) >= min_pages:
            mark(b, "running_line")

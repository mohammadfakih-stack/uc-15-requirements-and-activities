"""Outline sources: lists of (level, title, page) that say where the headings are, from
- PDF bookmarks            (author-declared, read by the PDF reader)
- PDF heading tags         (author-declared: H1..H6 in the PDF's structure tree, written by Word & co.)
- the contents page        (author-declared, printed: dot-leader lines, or Word's TOC 1/2/3 styles)
- Docling's layout model   (detected from how the pages look)
and place_outline(), which puts any such list onto our own text lines (our lines keep the text, the outline only
says which of them are headings and how deep).
"""
import copy
import difflib
import hashlib
import json
import os
import re
import unicodedata

import pymupdf

from reading.headings import heading_number, keyword_rank

# ---------------------------------------------------------------- matching an outline to our lines

ARABIC_FLUID = re.compile(r"[اأإآلـ]")         # letters PDF extraction swaps / stretches in Arabic


ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def key(text):
    """Letters and digits only, lower case, compatibility forms folded ('Ｐａｒｔ', 'ﻻ' -> 'part', 'لا'), Arabic-Indic
    digits as Western ones (a bookmark's 'مادة (4)' is the text's 'مادة ٤')."""
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", text or "").lower().translate(ARABIC_DIGITS))


def loose_key(text):
    """key() without the Arabic letters extraction tends to swap ('الصالحيات' vs 'الصلاحيات')."""
    return ARABIC_FLUID.sub("", key(text))


def same_title(line, title):
    a, b = key(line), key(title)
    if not a or not b:
        return False
    if a == b or loose_key(line) == loose_key(title):
        return True
    if min(len(a), len(b)) >= 12 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.9:
        return True
    return False


def unnumbered(title):
    """'2 Application of ...' -> ('2', 'Application of ...'); (None, title) when unnumbered."""
    number = heading_number(title)
    if not number or keyword_rank(title):
        return None, title
    rest = title.lstrip()[len(number):] if title.lstrip().startswith(number) else None
    return (number, rest.lstrip(" .-–:)")) if rest else (None, title)


def starts_title(line, title):
    """The line is the first part of a title that wraps onto more lines."""
    a, b = loose_key(line), loose_key(title)
    return len(a) >= 4 and len(a) < len(b) and b.startswith(a)


def is_title(text, max_len=150):
    """A heading title, not a paragraph: authors put whole numbered paragraphs in heading styles ('10.2.1 As
    viruses ... the following measures are designed to manage these risks:'), so tags / bookmarks can list
    sentences. Those are left to the numbering rules (number = clause, sentence = its text)."""
    t = " ".join((text or "").split())
    sentence = t.endswith(".") and (len(t) > 60 or len(t.split()) >= 5)
    # a list point carrying on: '(b) An independent operational risk management unit; and'
    list_point = (re.match(r"^\(?[a-z]{1,4}[.)]\s", t) and re.search(r"(;|,|and|or)\s*$", t))         or re.search(r"[;,]\s*(and|or|et|ou|و|أو)\s*$", t)
    return len(t) <= max_len and not t.endswith((":", ";")) and not sentence and not list_point


def _candidate(lines, i, title):
    """(hit lines, exactness) if lines[i] is (the start of) title, else None. exactness: 3 same words, 2 same
    letters / number put back / wrapped, 1 near-identical."""
    b = lines[i]
    number, bare = unnumbered(title)
    if number and heading_number(b.text) is None and same_title(b.text, bare):
        return [b], 2, number                    # title without its number (number drawn apart, removed)
    if same_title(b.text, title):
        tidy = lambda t: " ".join(t.split()).strip(" .:")
        exact = 3 if tidy(b.text) == tidy(title) else 2 if key(b.text) == key(title) else 1
        return [b], exact, None
    if starts_title(b.text, title):                # wrapped title: following lines continue it
        hit, joined = [b], b.text
        for nxt in lines[i + 1:i + 4]:
            joined = f"{joined} {nxt.text}"
            hit.append(nxt)
            if same_title(joined, title):
                return hit, 2, None
            if not starts_title(joined, title):
                return None
    return None


def place_outline(blocks, outline, source, start_order=-1, use_pages=True, page_slack=1, line_ok=None,
                  lookahead=150):
    """Mark the lines that the outline names as headings, in reading order (each title is looked for after the
    previous match). Returns (matched, entries). Among the lines that could be the title (on the entry's pages,
    or within the next `lookahead` lines when there are no pages), the one that looks like a heading and matches
    most exactly wins, earliest first: a body sentence that happens to start with the same words loses.
    use_pages: bookmarks, tags, Docling; a contents page's printed numbers don't match PDF pages, so no pages."""
    from reading.headings import body_font_size, looks_like_heading
    body = body_font_size(blocks)
    lines = [b for b in sorted(blocks, key=lambda x: x.order)
             if b.role is None and b.table_id is None and b.image is None and b.text.strip() and b.order > start_order]
    pointer, matched = 0, 0
    outline = [e for e in outline if is_title(e[1])]
    for level, title, page in outline:
        if not key(title):
            continue
        best = None
        for i in range(pointer, len(lines)):
            b = lines[i]
            if use_pages and page and b.page:
                if b.page > page + page_slack:
                    break                                  # past the entry's pages
                if b.page < page - page_slack:
                    continue
            elif i > pointer + lookahead:
                break
            if b.role is not None or (line_ok and not line_ok(b)):
                continue
            cand = _candidate(lines, i, title)
            if cand:
                rank = (looks_like_heading(b, body), cand[1])
                if best is None or rank > best[0]:
                    best = (rank, i, cand)
                if rank == (True, 3):
                    break                                  # can't do better
        if best is None:
            continue
        _, i, (hit, _, number) = best
        head = hit[0]
        if number:
            head.text, head.rich = f"{number} {head.text}", f"{number} {head.rich or head.text}"
        if len(hit) > 1:
            head.text = " ".join(x.text for x in hit)
            head.rich = " ".join((x.rich or x.text) for x in hit)
            for x in hit[1:]:
                x.role, x.noise_reason = "noise", "heading_wrap"
        head.role, head.level, head.level_source = "heading", max(1, int(level)), source
        matched += 1
        pointer = i + len(hit)
    return matched, len(outline)


def drop_translated(blocks, outline, page_slack=1):
    """Outline entries that name a heading in the set-aside translation column (cleaning.mark_parallel_columns:
    the French half of a bilingual law's bookmarks) aren't missed headings: leave them out before matching."""
    from collections import defaultdict
    by_page = defaultdict(list)
    for b in blocks:
        if b.noise_reason == "translation" and b.page:
            by_page[b.page].append(b)
    if not by_page:
        return outline
    arabic = lambda t: sum("؀" <= c <= "ۿ" or "ﭐ" <= c <= "﻿" for c in t)
    latin = lambda t: sum(c.isascii() and c.isalpha() for c in t)
    dropped_text = " ".join(b.text for bs in by_page.values() for b in bs)
    kept_text = " ".join(b.text for b in blocks if b.role is None and b.page in by_page)
    # different alphabets (Arabic | English): an entry written in the translation's alphabet is the translation's
    script = None
    if arabic(dropped_text) > latin(dropped_text) and latin(kept_text) > arabic(kept_text):
        script = arabic
    elif latin(dropped_text) > arabic(dropped_text) and arabic(kept_text) > latin(kept_text):
        script = latin
    keep = []
    for entry in outline:
        title, page = entry[1], entry[2] if len(entry) > 2 else None
        if script and script(title) > 0.5 * len([c for c in title if c.isalpha()]):
            continue
        bare = unnumbered(title)[1]
        near = [b for p in range((page or 0) - page_slack, (page or 0) + page_slack + 1) for b in by_page.get(p, [])]
        if not any(same_title(b.text, title) or same_title(b.text, bare) or starts_title(b.text, bare) for b in near):
            keep.append(entry)
    return keep


def trial(blocks, outline, source, **kw):
    """place_outline on copies; returns (copies, matched, entries) so a weak outline can be thrown away."""
    copies = [copy.copy(b) for b in blocks]
    matched, entries = place_outline(copies, outline, source, **kw)
    return copies, matched, entries


# ---------------------------------------------------------------- PDF heading tags

def tags_outline(path):
    """H1..H6 elements of a tagged PDF with their text: [(level, title, page)]. Empty when untagged."""
    out = []
    flags = pymupdf.TEXTFLAGS_DICT | pymupdf.TEXT_COLLECT_STRUCTURE

    def text_of(items):
        parts = []
        for it in items:
            if it.get("type") == 0:
                parts.append(" ".join("".join(s["text"] for s in ln["spans"]) for ln in it["lines"]))
            elif it.get("type") == 2:
                parts.append(text_of(it.get("blocks", [])))
        return " ".join(p for p in parts if p.strip())

    def walk(items, page):
        for it in items:
            if it.get("type") != 2:
                continue
            m = re.fullmatch(r"H([1-6])?", it.get("std") or "")
            if m:
                title = " ".join(text_of(it.get("blocks", [])).split())
                if title:
                    out.append((int(m.group(1) or 1), title, page))
            else:
                walk(it.get("blocks", []), page)

    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc):
            walk(page.get_text("dict", flags=flags)["blocks"], i + 1)
    # a heading split across a page break comes back twice in a row
    deduped = []
    for entry in out:
        if deduped and deduped[-1][0] == entry[0] and deduped[-1][2] + 1 == entry[2] and key(entry[1]) and \
                key(deduped[-1][1]).endswith(key(entry[1])):
            continue
        deduped.append(entry)
    return deduped


# ---------------------------------------------------------------- contents page

LEADER = re.compile(r"\s*(?:\.{3,}|…{2,}|·{3,}|_{3,}|\t+)\s*")
PAGE_AT_END = re.compile(r"\s+(\d{1,4}|[ivxlc]{1,6})\s*$", re.I)
PAGE_AT_START = re.compile(r"^\s*(\d{1,4})\s+(?=\S)")


def contents_outline(blocks):
    """Entries of the contents page: lines marked 'toc' by cleaning (dot leaders) or Word TOC styles.
    Returns ([(level, title, None)], order of the last contents line)."""
    entries = []
    toc_lines = [b for b in sorted(blocks, key=lambda x: x.order)
                 if (b.noise_reason == "toc" and LEADER.search(b.text or ""))
                 or (b.style_name or "").lower().startswith("toc ")]
    for b in toc_lines:
        # 'Title ...... 12' or, right-to-left, '1 ...... . title ٢': drop leaders and the page number at the end
        text = PAGE_AT_END.sub("", LEADER.sub(" ", b.text).strip())
        title = text.strip(" .:")
        if len(key(title)) < 2:
            continue
        style = re.match(r"toc\s+(\d)", (b.style_name or "").lower())
        entries.append([int(style.group(1)) if style else None, title, b])
    if not entries:
        return [], -1
    # level: Word TOC style; else numbering depth / keyword rank; else indentation; else 1
    for e in entries:
        if e[0] is None:
            rank, number = keyword_rank(e[1]), heading_number(e[1])
            e[0] = ("kw", rank) if rank else ("num", number.count(".") + 1) if number else None
    kw_ranks = sorted({e[0][1] for e in entries if isinstance(e[0], tuple) and e[0][0] == "kw"})
    xs = sorted({round(e[2].x0 / 8) for e in entries if e[2].x0 is not None})
    for e in entries:
        if isinstance(e[0], tuple):
            e[0] = kw_ranks.index(e[0][1]) + 1 if e[0][0] == "kw" else e[0][1]
        elif e[0] is None:
            e[0] = xs.index(round(e[2].x0 / 8)) + 1 if e[2].x0 is not None and len(xs) > 1 else 1
    last = max(e[2].order for e in entries)
    return [(lv, title, None) for lv, title, _ in entries], last


# ---------------------------------------------------------------- tocPDF (contents page -> bookmarks)

def tocpdf_outline(path, blocks, exe=None, timeout=300):
    """Run tocPDF unattended: the contents pages are the pages our cleaning marked 'toc', and the page offset
    (PDF page of printed page 1) comes from where the first contents titles actually appear in the text.
    tocPDF writes bookmarks into a copy of the PDF; they come back as [(level, title, page)].
    None when tocPDF isn't installed, the document has no contents page, or tocPDF fails."""
    import shutil
    import statistics
    import subprocess
    import tempfile
    exe = exe or os.environ.get("UC108_TOCPDF") or os.path.join(".venvs", "bm", "Scripts", "tocPDF")
    if not (os.path.exists(exe) or os.path.exists(exe + ".exe")):
        return None
    toc_lines = [b for b in sorted(blocks, key=lambda x: x.order)
                 if b.noise_reason == "toc" and b.page and LEADER.search(b.text or "")]
    if len(toc_lines) < 3:
        return None
    start, end = min(b.page for b in toc_lines), max(b.page for b in toc_lines)
    body = [b for b in sorted(blocks, key=lambda x: x.order) if b.page and b.page > end and b.role != "noise"]
    offsets = []
    for line in toc_lines[:8]:
        m = PAGE_AT_END.search(LEADER.sub(" ", line.text).strip())
        if not m or not m.group(1).isdigit():
            continue
        title = PAGE_AT_END.sub("", LEADER.sub(" ", line.text).strip()).strip(" .:")
        number, bare = unnumbered(title)
        hit = next((b for b in body if same_title(b.text, title) or (number and same_title(b.text, bare))), None)
        if hit:
            offsets.append(hit.page - int(m.group(1)) + 1)
    offset = int(statistics.median(offsets)) if offsets else 1
    folder = tempfile.mkdtemp(prefix="uc108_toc_")
    work = os.path.join(folder, "doc.pdf")
    shutil.copy(path, work)
    try:
        subprocess.run([exe, "-s", str(start), "-e", str(end), "-o", str(offset), "-i", work],
                       check=True, capture_output=True, timeout=timeout)
        with pymupdf.open(work) as doc:
            return [(lv, title, page) for lv, title, page in doc.get_toc()]
    except (subprocess.SubprocessError, OSError, RuntimeError):
        return None
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# ---------------------------------------------------------------- Docling

def threads():
    """CPU threads for Docling / OCR: UC108_THREADS, else every core."""
    return int(os.environ.get("UC108_THREADS") or os.cpu_count() or 4)


DOCLING_SECONDS_PER_PAGE = 30                   # time a page may take in Docling before it is given up (CPU)
DOCLING_MIN_SECONDS = 120


def docling_outline(pdf_path, cache_dir=None):
    """Section headers found by Docling (Egret large layout model + heading hierarchy): [(level, title, page)].
    Cached by file content (Docling takes seconds per page on a CPU). None if Docling isn't installed, crashed or ran
    out of time; the reason is in docling_outline.why. Docling runs in a child process: its native PDF parser can
    crash the whole process (an access violation on the OSMACC guide, 5 Nov), and the worker must survive that."""
    docling_outline.why = None
    cache_dir = cache_dir or os.environ.get("UC108_DOCLING_CACHE") or os.path.join(
        os.environ.get("UC108_STORAGE", "storage"), "docling_cache")
    with open(pdf_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    cached = os.path.join(cache_dir, digest + ".json")
    if os.path.exists(cached):
        return [tuple(x) for x in json.load(open(cached, encoding="utf-8"))]
    try:
        import docling  # noqa: F401
    except ImportError:
        docling_outline.why = "Docling is not installed"
        return None
    import subprocess
    import sys
    with pymupdf.open(pdf_path) as doc:
        pages = doc.page_count
    limit = max(DOCLING_MIN_SECONDS, pages * float(os.environ.get("UC108_DOCLING_SECONDS_PER_PAGE")
                                                  or DOCLING_SECONDS_PER_PAGE))
    os.makedirs(cache_dir, exist_ok=True)
    try:
        done = subprocess.run([sys.executable, "-m", "reading.outline", pdf_path, cached],
                              cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), timeout=limit,
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        docling_outline.why = f"Docling took longer than {int(limit)} s for {pages} pages; our reader is used"
        return None
    if done.returncode != 0 or not os.path.exists(cached):
        tail = (done.stderr or "").strip().splitlines()[-1:] or [f"exit code {done.returncode}"]
        docling_outline.why = f"Docling stopped ({tail[0][:200]}); our reader is used"
        return None
    return [tuple(x) for x in json.load(open(cached, encoding="utf-8"))]


def _docling_headers(pdf_path):
    """The Docling run itself (in the child process)."""
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (HeadingHierarchyOptions, LayoutObjectDetectionOptions,
                                                    PdfPipelineOptions)
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.types.doc import SectionHeaderItem
    o = PdfPipelineOptions()
    o.do_ocr = False
    o.heading_hierarchy_options = HeadingHierarchyOptions(enabled=True)
    o.layout_options = LayoutObjectDetectionOptions.from_preset("layout_egret_large")
    # only the section headers are used here: tables come from our own reader, so Docling's table step
    # (TableFormer, over half the time) is off unless UC108_DOCLING_TABLES=1
    o.do_table_structure = os.environ.get("UC108_DOCLING_TABLES", "0") == "1"
    o.accelerator_options = AcceleratorOptions(num_threads=threads(), device="cpu")
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=o)})
    doc = converter.convert(pdf_path).document
    return [(item.level, item.text, item.prov[0].page_no if item.prov else None)
            for item, _ in doc.iterate_items() if isinstance(item, SectionHeaderItem)]


if __name__ == "__main__":                          # child process: python -m reading.outline <pdf> <cache file>
    import sys
    found = _docling_headers(sys.argv[1])
    part = sys.argv[2] + ".tmp"
    with open(part, "w", encoding="utf-8") as f:
        json.dump(found, f, ensure_ascii=False)
    os.replace(part, sys.argv[2])                   # whole file or none


def number_consistent(outline):
    """Declared levels checked against the numbering: headings with the same heading word (none, 'Chapitre',
    'Article' ...) and the same number depth ('1.', '2.' ... '10.', or '3.1', '3.2') are siblings, so they get the
    level most of them have. Authors slip (Heading 1 on
    '1. Introduction', Heading 2 on '2.' to '10.' in the SEC insurance guidelines), and tags / bookmarks / contents
    copy the slip. Unnumbered entries and depths with a tie keep their level."""
    from collections import Counter
    from reading.headings import heading_number, keyword_rank
    depth = {}
    for i, (level, title, *_) in enumerate(outline):
        n = heading_number(title)
        if n:
            # same kind of heading word too: 'Partie I' and 'Chapitre 1' both have one-part numbers, not siblings
            depth[i] = (keyword_rank(title), n.count(".") + 1)
    usual = {}
    for d in set(depth.values()):
        counts = Counter(outline[i][0] for i, dd in depth.items() if dd == d).most_common()
        if len(counts) > 1 and counts[0][1] > counts[1][1]:
            usual[d] = counts[0][0]
    return [(usual[depth[i]], *e[1:]) if i in depth and depth[i] in usual else tuple(e) for i, e in enumerate(outline)]

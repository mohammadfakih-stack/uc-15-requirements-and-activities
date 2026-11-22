"""Clause breaking flow: where do the headings come from?

  1. Declared structure, used directly (in this order):
       PDF: bookmarks -> heading tags -> contents page (our reader, or tocPDF first)          Word: heading styles / outline levels -> contents
  2. Docling's layout model (PDF; a Word file is turned into a PDF first)
  3. Our rules (numbering, keywords, large titles, font size)

A step's outline is accepted only if it fits the document: at least MIN_HEADINGS of its entries are found in the
text, and at least MIN_SHARE of all its entries. Whatever source wins, our own rules then add what an outline
doesn't list (numbered sub-clauses '3.1.1 ...', appendix banners), the clause tree is built from our text, and the
validator runs. The report says which steps were tried, which one was used, and how confident the result is.

    from orchestrator import orchestrate
    blocks, toc, clauses, issues, report = orchestrate("policy.pdf")

order="docling_first" (default) runs step 2 before step 3; "rules_first" tries our rules first and uses Docling
only when the rules' result looks weak.
"""
import os
import shutil
import tempfile

from reading.cleaning import clean
from reading.docx_reader import read_docx
from reading.headings import looks_like_heading, body_font_size, mark_appendix_headings, mark_big_headings, mark_bookmark_headings, mark_image_numbered_paragraphs, mark_native_headings, mark_numbered_headings, mark_numbered_paragraphs, mark_part_headings, mark_style_headings, add_missing_parents, nest_restarted_numbering, mark_title_heading, normalize_levels
from reading.items import mark_items
from reading.outline import (contents_outline, docling_outline, drop_translated, number_consistent, tags_outline,
                             tocpdf_outline, trial)
from reading.pdf_reader import read_pdf
from reading.tables import mark_pdf_tables
from reading.tree import build_tree
from reading.validate import validate

MIN_HEADINGS, MIN_SHARE = 3, 0.6
SOURCE_WEIGHT = {"paragraphs": 0.5, "bookmarks": 1.0, "tags": 1.0, "word_styles": 1.0, "contents": 0.9, "contents_tocpdf": 0.9, "docling": 0.75,
                 "rules": 0.7}
REVIEW_BELOW = 0.6


def _rest_of_rules(blocks, toc=()):
    """Our rules after the outline is placed: they only touch lines that aren't headings yet."""
    mark_bookmark_headings(blocks, list(toc))
    mark_native_headings(blocks)
    mark_numbered_headings(blocks)
    mark_numbered_paragraphs(blocks)
    mark_part_headings(blocks)
    mark_appendix_headings(blocks)
    mark_big_headings(blocks)
    mark_image_numbered_paragraphs(blocks)
    mark_style_headings(blocks)
    mark_title_heading(blocks)
    add_missing_parents(blocks)
    nest_restarted_numbering(blocks)
    normalize_levels(blocks)


def _finish(blocks):
    mark_items(blocks)
    clauses = build_tree(blocks)
    return clauses, validate(blocks, clauses)


def _quality(clauses, issues):
    """0..1 from the result itself: errors, warnings per clause, and whether one clause swallowed the text."""
    heads = [c for c in clauses if c.heading]
    if len(heads) < MIN_HEADINGS:
        return 0.2
    sizes = [sum(len(t) for t in c.text) + sum(len(i.text) for i in c.items) for c in clauses]
    biggest = max(sizes) / (sum(sizes) or 1)
    errors = sum(1 for s, _, _ in issues if s == "error")
    warnings = sum(1 for s, _, _ in issues if s == "warning")
    q = 1.0 - min(0.4, warnings / max(len(heads), 1))
    if errors:
        q *= 0.5
    if biggest > 0.5:
        q *= 0.6
    return round(q, 2)


LONG_CLAUSE = 3 * 3500      # characters: about three pages


def _finer(a_clauses, a_issues, b_clauses, b_issues):
    """Outline a beats outline b when it scores at least as well and splits finer: a smaller largest clause and
    fewer clauses over about three pages (US PATRIOT Act: Docling 59,519 / 13 long, our rules 16,063 / 8)."""
    if _quality(a_clauses, a_issues) < _quality(b_clauses, b_issues):
        return False
    size = lambda cs: [sum(len(t) for t in c.text) + sum(len(i.text) for i in c.items) for c in cs]
    a, b = size(a_clauses), size(b_clauses)
    if not a or not b:
        return False
    return max(a) < max(b) and sum(s > LONG_CLAUSE for s in a) < sum(s > LONG_CLAUSE for s in b)


def _word_has_styles(blocks):
    body = body_font_size(blocks)
    return sum(1 for b in blocks if b.outline_lvl is not None and b.role is None
               and looks_like_heading(b, body)) >= MIN_HEADINGS


def _pdf_for(path):
    """PDF to show Docling: the file itself, or a Word file converted (MS Word here; LibreOffice on a server)."""
    if path.lower().endswith(".pdf"):
        return path
    sibling = os.path.splitext(path)[0] + ".pdf"          # tests keep a Word-made PDF next to the .docx
    if os.environ.get("UC108_DOCX_PDF_SIBLING") and os.path.exists(sibling):
        return sibling
    try:
        from reading.viewer import docx_to_pdf
        out = os.path.join(tempfile.mkdtemp(prefix="uc108_"), "doc.pdf")
        docx_to_pdf(path, out)
        return out
    except Exception:
        return None


class NotPdf(ValueError):
    """The file has a .pdf name but isn't a PDF: the caller falls back to the text it was given."""


def _read_pdf(path):
    """Our PDF reader; scanned pages (the whole file, or some pages of a digital PDF) are read by OCR instead.
    Returns (blocks, toc, ocr) with ocr = None or {'pages': [...], 'outline': [...], 'info': {...}}.
    UC108_OCR=0 switches OCR off (a scanned file is then refused, as before)."""
    import pymupdf
    from reading.pdf_reader import ScannedPdf
    use_ocr = os.environ.get("UC108_OCR", "1") != "0"
    with open(path, "rb") as f:                           # a web page saved under a .pdf name (a failed download)
        head = f.read(1024)
    if b"%PDF-" not in head:
        raise NotPdf(f"{path} is not a PDF (it starts {head[:40]!r})")
    try:
        blocks, toc = read_pdf(path)
        scanned = None
    except ScannedPdf:
        if not use_ocr:
            raise
        blocks, toc, scanned = [], pymupdf.open(path).get_toc(), "all"
    if scanned is None:
        if not use_ocr:
            return blocks, toc, None
        from reading.ocr_reader import scanned_pages
        scanned = scanned_pages(pymupdf.open(path))
        if not scanned:
            return blocks, toc, None
    try:
        n = pymupdf.open(path).page_count if scanned == "all" else len(scanned)
        ocr_blocks, outline, info = _ocr_in_child("read_scanned", path, None if scanned == "all" else scanned,
                                                  units=n)
    except Exception as e:                                # OCR failed or isn't installed: keep the text pages
        if scanned == "all":
            raise ScannedPdf(f"{path} looks scanned, needs OCR (OCR failed: {type(e).__name__}: {str(e)[:200]})")
        return blocks, toc, None
    pages = sorted({b.page for b in ocr_blocks}) if scanned == "all" else scanned
    # the page pictures the PDF reader kept as figures are the scans themselves
    kept = [b for b in blocks if b.page not in pages]
    if kept:
        # some pages scanned (a scanned cover letter in front of a digital document): sizes measured from pixels
        # aren't on the scale of the real fonts, so the scanned pages count as body text; their headings can
        # still come from numbering or an outline
        from reading.headings import body_font_size
        body = body_font_size(kept)
        for b in ocr_blocks:
            b.font_size, b.is_bold = body, False
    merged = sorted(kept + ocr_blocks, key=lambda b: (b.page, b.order))
    for i, b in enumerate(merged):
        b.order = i
    return merged, toc, {"pages": pages, "outline": outline, "info": info}


class OcrFailed(RuntimeError):
    """The OCR child process stopped (crash, error, missing package or time limit)."""


OCR_SECONDS_PER_PAGE = 60   # time limit for the OCR child: per page (or per picture), at least OCR_MIN_SECONDS
OCR_MIN_SECONDS = 300


def _ocr_in_child(func, *args, units=1):
    """ocr_reader.<func>(*args) in a child process, as Docling already runs: a native crash in OCR (an access
    violation on an MLCU circular, 2026-11-17) then ends only the child. Raises OcrFailed if the child doesn't
    finish cleanly."""
    import pickle
    import subprocess
    import sys
    tmp = tempfile.mkdtemp(prefix="uc108_ocr_")
    inp, out = os.path.join(tmp, "in.pkl"), os.path.join(tmp, "out.pkl")
    try:
        with open(inp, "wb") as f:
            pickle.dump((func, args), f)
        code = ("import pickle, sys; from reading import ocr_reader as o; "
                "f, a = pickle.load(open(sys.argv[1], 'rb')); r = getattr(o, f)(*a); "
                "pickle.dump(r, open(sys.argv[2], 'wb'))")
        limit = max(OCR_MIN_SECONDS, units * OCR_SECONDS_PER_PAGE)
        try:
            done = subprocess.run([sys.executable, "-c", code, inp, out],
                                  cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), timeout=limit,
                                  capture_output=True, text=True, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            raise OcrFailed(f"OCR took longer than {limit} s")
        if done.returncode != 0 or not os.path.exists(out):
            tail = (done.stderr or "").strip().splitlines()[-1:] or [f"exit code {done.returncode}"]
            raise OcrFailed(f"OCR stopped ({tail[0][:200]}; exit code {done.returncode})")
        with open(out, "rb") as f:
            return pickle.load(f)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _read_figures(path, blocks):
    """Text in pictures (tables pasted as screenshots, diagrams, cover banners): ocr_reader.read_figures, in a child
    process. Without Docling / RapidOCR, or if OCR fails, the pictures stay pictures."""
    if os.environ.get("UC108_FIGURE_OCR", "1") == "0":
        return blocks
    figures = [b for b in blocks if b.image is not None and b.role != "noise" and not b.image_text]
    if not figures:                                       # nothing to read: no child process
        return blocks
    try:
        return _ocr_in_child("read_figures", path, blocks, units=len(figures))
    except OcrFailed:
        return blocks


LONG_PARAGRAPH = 100        # characters: shorter lines before the first / after the last such paragraph are
                            # letterhead, reference, date, greeting, signature
SENTENCE_LINE = 50          # average characters per line of running text
LETTER_MAX_PAGES = 3        # paragraph mode trims letterhead / signature freely only up to this many pages,
LETTER_MAX_TRIM = 0.2       # and beyond it only when the trim is at most this share of the text


def _paragraph_mode(blocks, keep=()):
    """Documents without headings: every paragraph becomes a clause 'Paragraph n'. Paragraphs are split the way
    the clause tree splits them (tree.same_paragraph); list items and the line after a lead-in ending in ':' stay
    in their paragraph. Short lines before the first and after the last long paragraph (letterhead, reference,
    date, signature) stay out of the clauses. Headings in `keep` (the few real ones, with text under them) stay,
    and the paragraphs go under them. Returns the new blocks, or None when there's no long paragraph."""
    import copy
    from reading.blocks import Block
    from reading.items import match_item
    from reading.tree import join_lines, same_paragraph
    blocks = [copy.copy(b) for b in sorted(blocks, key=lambda b: b.order)]
    for b in blocks:
        if b.role == "heading" and b.text not in keep:
            b.role, b.level, b.level_source = None, None, None
    body = [b for b in blocks if b.role is None and b.image is None and b.text.strip()]
    paras, prev = [], None                                # [[first block, text so far, lines], ...]
    for b in body:
        joins = prev is not None and (b.table_id is not None and prev.table_id == b.table_id
                                      or same_paragraph(prev, b)
                                      or match_item(b.text, None)[0] is not None
                                      or prev.text.rstrip().endswith(":"))
        if joins and paras:
            paras[-1][1] = join_lines(paras[-1][1], b.text)
            paras[-1][2] += 1
        else:
            paras.append([b, b.text, 1])
        prev = b
    # running text: long, in long lines (a block of short lines is a letterhead, an address, a signature)
    long_ = [i for i, (_, text, lines) in enumerate(paras)
             if len(text) >= LONG_PARAGRAPH and len(text) / lines >= SENTENCE_LINE]
    if not long_:
        return None
    first, last = long_[0], long_[-1]
    # a letter's letterhead and signature are a small part of it: in a longer document (over 3 pages) where the
    # trim would take more than a fifth of the text, the short-line runs are part of the content (two-column laws)
    trimmed = sum(len(p[1]) for i, p in enumerate(paras) if i < first or i > last)
    pages = len({b.page for b in body if b.page})
    if pages > LETTER_MAX_PAGES and trimmed > LETTER_MAX_TRIM * sum(len(p[1]) for p in paras):
        first, last = 0, len(paras) - 1
    # kept headings above the first paragraph: letterhead lines, unless the content starts right below them
    # (a subject line, a 'Disclaimer' heading)
    for b in blocks:
        if b.role == "heading" and b.order < paras[first][0].order:
            nxt = next((p for p in paras if p[0].order > b.order), None)
            between = [x for x in blocks if x.role == "heading" and b.order < x.order < (nxt[0].order if nxt else 10 ** 9)]
            if nxt is not paras[first] or between:
                b.role, b.level, b.level_source, b.noise_reason = "noise", None, None, "front_matter"
    for i, (b, _, _) in enumerate(paras):                # letter parts around the content
        if i < first or i > last:
            for x in body:
                if x.order >= b.order and (i + 1 >= len(paras) or x.order < paras[i + 1][0].order):
                    x.role, x.noise_reason = "noise", "front_matter" if i < first else "closing"
    starts = {b.order for b, _, _ in paras[first:last + 1]}
    out, n = [], 0
    for b in blocks:
        if b.order in starts:
            n += 1
            out.append(Block(text=f"Paragraph {n}", page=b.page, order=0, role="heading", level=9,  # under a kept heading
                             level_source="paragraph", font_size=b.font_size, x0=b.x0, y0=b.y0, x1=b.x1, y1=b.y0))
        out.append(b)
    for i, b in enumerate(out):
        b.order = i
    normalize_levels(out)
    return out


def _supplement(blocks, outline, step, **kw):
    """Our rules first, then the outline fills only the headings they missed (tags where authors put heading
    styles on paragraphs; MAS chapter titles whose numbers were drawn apart). Returns (copies, matched, entries)."""
    import copy
    from reading.outline import place_outline
    copies = [copy.copy(b) for b in blocks]
    mark_native_headings(copies)
    mark_numbered_headings(copies)
    mark_numbered_paragraphs(copies)
    mark_part_headings(copies)
    mark_appendix_headings(copies)
    body = body_font_size(copies)
    # the outline only adds lines that also look like headings (bold / bigger): tagged body sentences don't
    matched, entries = place_outline(copies, outline, step, line_ok=lambda b: looks_like_heading(b, body), **kw)
    return copies, matched, entries


def orchestrate(path, order="docling_first", use_docling=True, contents_reader="ours", tags_mode="auto"):
    """contents_reader: "ours" (default, measured better) or "tocpdf_first" (tocPDF, then ours if it doesn't fit).
    tags_mode: "first" (heading tags are the outline), "supplement" (our rules first, tags fill what they miss) or
    "auto" (default: build both, keep the one the validator rates higher; authors put heading styles on
    paragraphs in some documents, where our numbering rules are right, and tags are right in others)."""
    is_pdf = path.lower().endswith(".pdf")
    ocr = None
    if is_pdf:
        blocks, toc, ocr = _read_pdf(path)
    else:
        blocks, toc = read_docx(path)
    if not is_pdf and os.environ.get("UC108_AR_LEXICON_LEARN", "1") != "0":
        from core.arabic_lexicon import add_word_file
        add_word_file(path, blocks)          # Arabic words of a Word file are correct: they feed the PDF repair
    clean(blocks, toc)
    blocks = _read_figures(path, blocks)
    mark_pdf_tables(blocks)
    report = {"steps": []}
    if ocr:
        report["ocr"] = dict(ocr["info"], scanned_pages=len(ocr["pages"]))

    def note(step, matched=None, entries=None, accepted=False, why=""):
        report["steps"].append({"step": step, "matched": matched, "entries": entries, "accepted": accepted,
                                "why": why})

    def accept_outline(step, outline, **kw):
        if not outline:
            note(step, 0, 0, why="none in the document")
            return None
        outline = number_consistent(drop_translated(blocks, outline))
        copies, matched, entries = trial(blocks, outline, step, **kw)
        ok = matched >= MIN_HEADINGS and matched >= MIN_SHARE * entries
        note(step, matched, entries, ok, "" if ok else "too few entries found in the text")
        return (copies, matched / entries) if ok else None

    chosen, share, finished = None, 1.0, None
    # ---- 1. declared structure
    if is_pdf:
        steps = [("bookmarks", [tuple(t) for t in toc], {}), ("tags", None, {})]
        if contents_reader == "tocpdf_first":
            steps.append(("contents_tocpdf", None, {}))
        steps.append(("contents", None, {"use_pages": False}))
        for step, outline, kw in steps:
            if step == "tags":
                outline = number_consistent(tags_outline(path))
                if tags_mode in ("supplement", "auto") and len(outline) >= MIN_HEADINGS:
                    sup, matched, entries = _supplement(blocks, outline, "tags")
                    first = accept_outline("tags", outline) if tags_mode == "auto" else None
                    _rest_of_rules(sup)
                    done_sup = _finish(sup)
                    if first:
                        _rest_of_rules(first[0])
                        done_first = _finish(first[0])
                        q_first, q_sup = _quality(*done_first), _quality(*done_sup)
                        use_sup = q_sup > q_first
                        note("tags", matched, entries, True, f"auto: tags first {q_first}, supplement {q_sup} -> "
                             f"{'supplement' if use_sup else 'tags first'}")
                        blocks, share, finished = (sup, 1.0, done_sup) if use_sup else (first[0], first[1], done_first)
                    else:
                        note("tags", matched, entries, True, "supplement: rules first, tags fill missed headings")
                        blocks, finished = sup, done_sup
                    chosen = "tags"
                    break
            if step == "contents_tocpdf":
                outline = tocpdf_outline(path, blocks)
            if step == "contents":
                outline, last = contents_outline(blocks)
                kw = dict(kw, start_order=last)
            got = accept_outline(step, outline, **kw)
            if got:
                (blocks, share), chosen = got, step
                break
    else:
        if _word_has_styles(blocks):
            chosen = "word_styles"
            note("word_styles", accepted=True)
        else:
            note("word_styles", why="fewer than 3 heading-styled paragraphs")
            outline, last = contents_outline(blocks)
            got = accept_outline("contents", outline, use_pages=False, start_order=last)
            if got:
                (blocks, share), chosen = got, "contents"

    if finished:
        clauses, issues = finished
    elif chosen:
        _rest_of_rules(blocks)
        clauses, issues = _finish(blocks)
    else:
        # ---- 2 and 3: Docling and our rules, in the requested order
        def try_docling():
            if not use_docling:
                note("docling", why="switched off")
                return None
            if ocr and all(b.page in ocr["pages"] for b in blocks if b.page):
                outline = ocr["outline"]                  # all pages scanned: the OCR run already found the headers
            else:
                pdf = _pdf_for(path)
                try:
                    outline = docling_outline(pdf) if pdf else None
                finally:                                  # a Word file's PDF copy was made for this: remove it
                    if pdf and pdf not in (path, os.path.splitext(path)[0] + ".pdf"):
                        shutil.rmtree(os.path.dirname(pdf), ignore_errors=True)
                if outline is not None and ocr:           # digital pages from Docling, scanned ones from the OCR run
                    outline = sorted([h for h in outline if h[2] not in ocr["pages"]] + list(ocr["outline"]),
                                     key=lambda h: h[2] or 0)
            if outline is None:
                note("docling", why=getattr(docling_outline, "why", None) or "Docling or a PDF version not available")
                return None
            return accept_outline("docling", outline, use_pages=is_pdf)

        def run_rules(on_blocks):
            _rest_of_rules(on_blocks, ())
            c, i = _finish(on_blocks)
            return c, i

        if ocr and all(b.page in ocr["pages"] for b in blocks if b.page):
            order = "docling_first"       # a scan: Docling's headings came free with the OCR run, use them first
        if order == "docling_first":
            import copy
            plain = [copy.copy(b) for b in blocks]        # before Docling's headings are placed
            got = try_docling()
            if got:
                (blocks, share), chosen = got, "docling"
                _rest_of_rules(blocks)
                clauses, issues = _finish(blocks)
                # Docling's outline passing the checks doesn't make it the better one: our rules can split finer
                ruled = [copy.copy(b) for b in plain]
                r_clauses, r_issues = run_rules(ruled)
                if _finer(r_clauses, r_issues, clauses, issues):
                    blocks, share, chosen = ruled, 1.0, "rules"
                    clauses, issues = r_clauses, r_issues
                    note("rules", accepted=True, why="finer than Docling's outline")
            else:
                chosen = "rules"
                clauses, issues = run_rules(blocks)
                note("rules", accepted=True)
        else:
            import copy
            saved = [copy.copy(b) for b in blocks]
            clauses, issues = run_rules(blocks)
            q = _quality(clauses, issues)
            note("rules", accepted=q >= REVIEW_BELOW, why=f"quality {q}")
            chosen = "rules"
            if q < REVIEW_BELOW:
                blocks = saved
                got = try_docling()
                if got:
                    (blocks, share), chosen = got, "docling"
                    _rest_of_rules(blocks)
                    clauses, issues = _finish(blocks)
                else:
                    blocks = saved
                    clauses, issues = run_rules(blocks)

    from reading.headings import heading_number
    heads = [c for c in clauses if c.heading]
    empty = [c for c in heads if not any(t.strip() for t in c.text) and not c.items and not c.children and not c.images]
    # junk 'headings': empty and unnumbered (dates, reference numbers on a letterhead). Numbered headings are
    # structure even when there's little under them
    junk = [c for c in empty if not heading_number(c.heading)]
    if len(heads) < MIN_HEADINGS or len(junk) > 0.5 * len(heads):
        # no real headings (a letter, a circular, a notice), or 'headings' that are mostly empty clauses (dates,
        # reference numbers on a letterhead): one clause per paragraph, flagged for review
        paragraphs = _paragraph_mode(blocks, keep={c.heading for c in heads if c not in empty})
        if paragraphs:
            blocks, (clauses, issues) = paragraphs, _finish(paragraphs)
            chosen, share = "paragraphs", 1.0
            note("paragraphs", accepted=True, why="fewer than 3 headings: one clause per paragraph")
    quality = _quality(clauses, issues) if chosen != "paragraphs" else 1.0   # paragraph clauses: no heading checks
    confidence = SOURCE_WEIGHT[chosen] * min(1.0, share) * quality
    if ocr:                                               # OCR'd text: as sure as the OCR is
        confidence *= ocr["info"]["confidence"]
    confidence = round(confidence, 2)
    report.update(source=chosen, quality=quality, confidence=confidence, review=confidence < REVIEW_BELOW)
    return blocks, toc, clauses, issues, report

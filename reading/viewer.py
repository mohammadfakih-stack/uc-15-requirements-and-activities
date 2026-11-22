"""Local HTML viewer for stored documents: original pages on the left, stored clauses on the right."""
import os
import re
import unicodedata
from html import escape

import pymupdf

LEVEL_COLORS = ["#6b7280", "#2563eb", "#16a34a", "#d97706", "#9333ea", "#dc2626"]

CSS = """
body { font-family: Segoe UI, Arial, sans-serif; margin: 0; background: #f8fafc; color: #111827; }
h1 { font-size: 20px; margin: 10px 16px; } h1 a { font-size: 13px; font-weight: 400; margin-left: 12px; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; padding: 0 12px; }
.col { height: calc(100vh - 60px); overflow-y: auto; }
.page img { width: 100%; border: 1px solid #cbd5e1; margin-bottom: 8px; display: block; }
.page .no { font-size: 12px; color: #64748b; }
.missing { padding: 24px; color: #64748b; }
.clause { border: 2px solid; border-radius: 8px; margin: 10px 0; background: #fff; }
.clause > .head { padding: 6px 10px; font-weight: 600; color: #fff; border-radius: 5px 5px 0 0; cursor: pointer; }
.clause > .head .id { font-weight: 400; opacity: .8; font-size: 12px; margin-left: 8px; }
.pg { font-size: 11px; background: rgba(255,255,255,.25); border-radius: 4px; padding: 0 5px; margin-left: 8px; }
.clause > .body { padding: 8px 12px; }
.text { margin: 4px 0; }
.items { margin: 6px 0; padding-left: 0; list-style: none; }
.items .items { margin-left: 22px; }
.item { margin: 3px 0; }
.label { display: inline-block; min-width: 52px; font-family: Consolas, monospace; font-size: 12px;
         color: #374151; background: #f3f4f6; border-radius: 4px; padding: 0 4px; margin-right: 6px; }
table.md { border-collapse: collapse; margin: 6px 0; font-size: 13px; }
table.md td, table.md th { border: 1px solid #cbd5e1; padding: 4px 8px; vertical-align: top; text-align: left; }
table.md th { background: #f1f5f9; }
img.figure { max-width: 100%; border: 1px solid #cbd5e1; margin: 6px 0; display: block; }
a { color: #1d4ed8; }
ul.docs { line-height: 1.9; }
"""

SCRIPT = """
function goto(p) {
  const el = document.getElementById('page' + p);
  if (el) el.scrollIntoView({behavior: 'smooth', block: 'start'});
}
"""


def original_path(files_dir, document):
    return os.path.join(files_dir, f"{document['file_hash']}.{document['file_type']}")


def view_pdf(files_dir, document):
    """PDF to show on the left: the original PDF, or for Word a PDF copy made by Word (cached).
    None if the original file isn't stored."""
    original = original_path(files_dir, document)
    if not os.path.isfile(original):
        return None
    if document["file_type"] == "pdf":
        return original
    pdf = os.path.join(files_dir, f"{document['file_hash']}.view.pdf")
    if not os.path.isfile(pdf):
        docx_to_pdf(original, pdf)
    return pdf


def docx_to_pdf(path, out_pdf):
    import pythoncom
    import win32com.client
    pythoncom.CoInitialize()                       # each server thread needs its own COM setup
    try:
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        try:
            d = word.Documents.Open(os.path.abspath(path), ReadOnly=True, AddToRecentFiles=False)
            # show the final text, as the clauses are read (tracked changes accepted, no comment balloons)
            d.TrackRevisions = False
            d.Revisions.AcceptAll()
            if d.Comments.Count:
                d.DeleteAllComments()
            d.SaveAs2(os.path.abspath(out_pdf), FileFormat=17)
            d.Close(False)
        finally:
            word.Quit()
    finally:
        pythoncom.CoUninitialize()


def page_png(pages_dir, pdf_path, file_hash, number, dpi=80):
    """PNG of one page (cached on disk)."""
    folder = os.path.join(pages_dir, file_hash[:16])
    os.makedirs(folder, exist_ok=True)
    png = os.path.join(folder, f"p{number}.png")
    if not os.path.isfile(png):
        doc = pymupdf.open(pdf_path)
        if not 1 <= number <= doc.page_count:
            return None
        doc[number - 1].get_pixmap(dpi=dpi).save(png)
    return png


def simplify(text):
    """Letters and digits only, in any script."""
    return re.sub(r"[\W_]", "", _plain(text))


def clause_pages(tree, pdf_path):
    """Page where each clause starts, found by searching its heading (+ first words) in the pages."""
    doc = pymupdf.open(pdf_path)
    page_text = [simplify(p.get_text()) for p in doc]
    page_keys = []
    pages, start = {}, 0

    def first_words(node):
        for piece in node["content"]:
            if piece["type"] == "paragraph":
                return simplify(piece["text"])[:30]
        return ""

    def page_by_words(node, ahead=3, share=0.75):
        """No exact match: the first nearby page holding most of the clause's first words, in any order."""
        text = next((p["text"] for p in node["content"] if p["type"] == "paragraph"), "")
        wanted = {_key(w) for w in _tokens(f'{node["heading"]} {text}', first=10)}
        if len(wanted) < 4:
            return None
        if not page_keys:
            page_keys.extend({_key(w[4]) for w in _page_words(p)} for p in doc)
        return next((i for i in range(start, min(start + ahead, len(page_keys)))
                     if len(wanted & page_keys[i]) >= share * len(wanted)), None)

    def walk(nodes):
        nonlocal start
        for n in nodes:
            heading, words = simplify(n["heading"]), first_words(n)
            # (key, how many pages ahead it may be found): short keys like '441' only nearby,
            # so an accidental match far away can't push the search past the real page
            keys = [(heading + words, len(page_text)), (words if len(words) >= 15 else "", len(page_text)),
                    (heading, len(page_text) if len(heading) >= 8 else 3)]
            for key, ahead in keys:
                if not key:
                    continue
                hit = next((i for i in range(start, min(start + ahead, len(page_text))) if key in page_text[i]), None)
                if hit is not None:
                    pages[n["clause_id"]] = hit + 1
                    start = hit
                    break
            else:
                hit = page_by_words(n)
                if hit is not None:
                    pages[n["clause_id"]] = hit + 1
                    start = hit
            walk(n["children"])
            # no own text: only the heading was searched (it may hit the table of contents) ->
            # the clause starts where its first sub-clause starts
            child_page = pages.get(n["children"][0]["clause_id"]) if n["children"] else None
            if not n["content"] and child_page and pages.get(n["clause_id"], 0) < child_page:
                pages[n["clause_id"]] = child_page

    walk(tree)
    return pages


def items_html(items):
    out = '<ul class="items">'
    for it in items:
        out += (f'<li class="item"><span class="label">{escape(it["key"])}</span>{it["html"]}'
                f'{items_html(it["children"]) if it["children"] else ""}</li>')
    return out + "</ul>"


def cell_attrs(style):
    """HTML attributes for a stored cell style: colours, row / column span."""
    if not style:
        return ""
    css = (f"background:{style['bg']};" if style.get("bg") else "") + \
          (f"color:{style['color']};" if style.get("color") else "")
    out = f' style="{css}"' if css else ""
    out += f' rowspan="{style["rowspan"]}"' if style.get("rowspan", 1) > 1 else ""
    out += f' colspan="{style["colspan"]}"' if style.get("colspan", 1) > 1 else ""
    return out


def table_html(piece):
    """Stored table as HTML, with cell colours and merged cells when the table has them. A cell covered by a
    merged cell above or to its left (empty in the stored rows) is left out."""
    out = '<table class="md">'
    header_styles, styles = piece.get("header_styles") or [], piece.get("styles") or []
    covered = set()

    def row_html(cells, row_styles, r, tag):
        html = ""
        for c, text in enumerate(cells):
            if (r, c) in covered:
                continue
            style = row_styles[c] if c < len(row_styles) else {}
            for dr in range(style.get("rowspan", 1)):
                for dc in range(style.get("colspan", 1)):
                    if dr or dc:
                        covered.add((r + dr, c + dc))
            html += f"<{tag}{cell_attrs(style)}>{text}</{tag}>"
        return "<tr>" + html + "</tr>"
    if piece.get("header_html"):
        out += row_html(piece["header_html"], header_styles, -1, "th")
    for r, row in enumerate(piece["rows_html"]):
        out += row_html(row, styles[r] if r < len(styles) else [], r, "td")
    return out + "</table>"


def clause_html(node, pages):
    color = LEVEL_COLORS[min(node["level"], len(LEVEL_COLORS) - 1)]
    page = pages.get(node["clause_id"])
    html = f'<div class="clause" style="border-color:{color}">'
    html += (f'<div class="head" style="background:{color}" onclick="goto({page or 1})">'
             f'{escape(node["heading"] or "")}<span class="id">#{node["clause_id"]} · L{node["level"]}</span>'
             f'{f"<span class=pg>p{page}</span>" if page else ""}</div><div class="body">')
    for piece in node["content"]:
        if piece["type"] == "paragraph":
            html += f'<p class="text">{piece["html"]}</p>'
        elif piece["type"] == "table":
            html += table_html(piece)
        elif piece["type"] == "items":
            html += items_html(piece["items"])
        elif piece["type"] == "image" and not piece.get("hidden"):
            html += f'<img class="figure" src="{escape(piece["url"])}" alt="figure">'
    for child in node["children"]:
        html += clause_html(child, pages)
    return html + "</div></div>"


def document_page(body, pdf_path):
    """Side-by-side page for one stored document (body = API response for the document)."""
    document, tree = body["document"], [n for n in body["clauses"] if n["heading"] is not None]
    if pdf_path:
        count = pymupdf.open(pdf_path).page_count
        left = "".join(f'<div class="page" id="page{n}"><div class="no">page {n}</div>'
                       f'<img src="/documents/{document["document_id"]}/pages/{n}" loading="lazy"></div>'
                       for n in range(1, count + 1))
        pages = clause_pages(tree, pdf_path)
    else:
        left = ('<div class="missing">The original file of this document isn\'t stored. '
                'Upload it once more (POST /documents) to keep a copy and show its pages here.</div>')
        pages = {}
    right = (f'<div class="summary">{body["clause_count"]} clauses</div>'
             + "".join(clause_html(n, pages) for n in tree))
    title = escape(document["title"] or document["file_name"])
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title><style>{CSS}</style>"
            f"<script>{SCRIPT}</script></head><body><h1>{title}<a href='/view'>all documents</a></h1>"
            f"<div class='grid'><div class='col'>{left}</div><div class='col'>{right}</div></div></body></html>")


def list_page(documents):
    rows = "".join(f'<li><a href="/documents/{d["document_id"]}/view">{escape(d["title"] or d["file_name"])}</a> '
                   f'<small>({escape(d["file_name"])}, {escape(d["uploaded_at"][:10])})</small></li>'
                   for d in documents)
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>Stored documents</title>"
            f"<style>{CSS}</style></head><body><h1>Stored documents</h1>"
            f"<ul class='docs'>{rows or '<li>No documents yet</li>'}</ul></body></html>")


# ---- where a clause sits on the page (highlight in the frontend) --------------------------------------
# Matching runs on the page's words in reading order (not on search_for, which returns one rect per line
# when a phrase wraps, so a clause ending in a wrapped phrase lost its last line).

def _plain(text):
    """Lowercase, compatibility forms as plain letters, no combining marks."""
    return "".join(c for c in unicodedata.normalize("NFKC", (text or "").lower()) if not unicodedata.combining(c))


def _norm(word):
    """Word for matching: lowercase, punctuation stripped at both ends ('business.' -> 'business',
    '1.1.1' stays '1.1.1', so '1.2' never matches inside '1.1.2')."""
    return re.sub(r"^\W+|\W+$", "", _plain(word))


def _tokens(text, first=None, last=None):
    words = [w for w in (_norm(x) for x in re.findall(r"\S+", text or "")) if w]
    if first is not None:
        return words[:first]
    if last is not None:
        return words[-last:]
    return words


def _right_to_left(text):
    kinds = [unicodedata.bidirectional(c) for c in text]
    return sum(k in ("R", "AL") for k in kinds) > sum(k == "L" for k in kinds)


def _page_words(page):
    """[(x0, y0, x1, y1, normalized word)] in reading order: sorted top to bottom, a right-to-left line from its right end."""
    lines = []
    for w in page.get_text("words", sort=True):
        if lines and min(w[3], lines[-1][0][3]) - max(w[1], lines[-1][0][1]) > 0.5 * (w[3] - w[1]):
            lines[-1].append(w)
        else:
            lines.append([w])
    ordered = []
    for line in lines:
        ordered += sorted(line, key=lambda w: -w[0]) if _right_to_left(" ".join(w[4] for w in line)) else line
    return [(w[0], w[1], w[2], w[3], _norm(w[4])) for w in ordered if _norm(w[4])]


def _find(words, tokens, start=0):
    """Index of the first run of `tokens` in `words` at or after `start`, else None."""
    n = len(tokens)
    if not n:
        return None
    for i in range(start, len(words) - n + 1):
        if all(words[i + k][4] == tokens[k] for k in range(n)):
            return i
    return None


def _key(word):
    return "".join(sorted(word))


def _find_close(words, tokens, start=0, share=0.75):
    """(first, last) index of the best short stretch holding most of `tokens`, in any order and with their letters in any
    order: a PDF's text layer can swap neighbouring words or a ligature's letters and split a word. Only when no exact match."""
    n = len(tokens)
    if n < 3:
        return None
    wanted = {_key(t) for t in tokens}
    span = n + 3
    best, found = 0, None
    for i in range(start, len(words)):
        if _key(words[i][4]) not in wanted:
            continue
        hits = [k for k in range(i, min(i + span, len(words))) if _key(words[k][4]) in wanted]
        count = len({_key(words[k][4]) for k in hits})
        if count > best:
            best, found = count, (hits[0], hits[-1])
    return found if best >= share * len(wanted) else None


def _text_area(page):
    """Left / right edges and top / bottom of the page's text (a box as wide as the text column)."""
    blocks = [b for b in page.get_text("blocks") if b[4].strip()]
    if not blocks:
        r = page.rect
        return r.x0 + 36, r.x1 - 36, r.y0 + 36, r.y1 - 36
    return min(b[0] for b in blocks), max(b[2] for b in blocks), min(b[1] for b in blocks), max(b[3] for b in blocks)


def clause_regions(pdf_path, start_page, heading, number, first_text, last_text, max_pages=4, look_back=True):
    """Boxes covering a clause on the original pages: from its heading (or first words) to the last word
    of its own text. Returns [{page, x0, y0, x1, y1}] as fractions of the page size (0-1), so they can be
    laid over the page image at any zoom. [] if the clause can't be found.
    Not found on start_page -> the page before is tried once (a heading without own text gets the page of
    its first sub-clause, which can be the next page)."""
    found = _clause_regions(pdf_path, start_page, heading, number, first_text, last_text, max_pages)
    if not found and look_back and start_page > 1:
        found = _clause_regions(pdf_path, start_page - 1, heading, number, first_text, last_text, max_pages)
    return found


def _clause_regions(pdf_path, start_page, heading, number, first_text, last_text, max_pages):
    doc = pymupdf.open(pdf_path)
    if not 1 <= start_page <= doc.page_count:
        return []
    pages = list(range(start_page - 1, min(doc.page_count, start_page - 1 + max_pages)))
    flat = []                                   # (x0, y0, x1, y1, word, page index) across the pages
    for i in pages:
        flat += [(*w, i) for w in _page_words(doc[i])]
    on_start_page = sum(1 for w in flat if w[5] == pages[0])

    heading_tokens = _tokens(heading)
    no_number = heading_tokens[1:] if number and heading_tokens[:1] == [_norm(number)] else heading_tokens
    starts = [
        ([_norm(number)] + _tokens(first_text, first=4)) if number and first_text else [],
        heading_tokens[:8] if heading_tokens != [_norm(number or "")] else [],    # never a bare number
        no_number[:8],
        _tokens(first_text, first=6),
    ]
    begin = next((hit for hit in (_find(flat[:on_start_page], tokens) for tokens in starts) if hit is not None), None)
    if begin is None:
        close = next((hit for hit in (_find_close(flat[:on_start_page], tokens) for tokens in starts) if hit), None)
        begin = close[0] if close else None
    if begin is None:
        return []

    end = begin + max(1, len(heading_tokens)) - 1          # heading only: its own line
    for n in (8, 5, 3):
        tokens = _tokens(last_text, last=n)
        hit = _find(flat, tokens, begin)
        if hit is not None:
            end = hit + len(tokens) - 1
            break
    else:
        close = _find_close(flat, _tokens(last_text, last=8), begin)
        if close:
            end = close[1]
    end = min(end, len(flat) - 1)

    regions = []
    for i in pages:
        if i < flat[begin][5] or i > flat[end][5]:
            continue
        p = doc[i]
        left, right, top, bottom = _text_area(p)
        in_clause = [w for w in flat[begin:end + 1] if w[5] == i]
        y0 = min(w[1] for w in in_clause) if i == flat[begin][5] else top
        y1 = max(w[3] for w in in_clause) if i == flat[end][5] else bottom
        w, h = p.rect.width, p.rect.height
        regions.append({"page": i + 1, "x0": max(0, (left - 4) / w), "y0": max(0, (y0 - 3) / h),
                        "x1": min(1, (right + 4) / w), "y1": min(1, (y1 + 3) / h)})
    return regions

"""Scanned PDF pages: read by OCR, returned as the same Blocks the PDF reader makes.

One Docling run per document (layout model Egret large + RapidOCR + TableFormer) gives:
- the OCR text lines with their boxes      -> one Block per visual row (text, page, x0/y0/x1/y1)
- the layout labels                         -> reading order (Docling's page header / footer labels are not
                                               trusted: on scans it gives them to headings at the top of a page;
                                               the cleaning step finds running lines as for digital PDFs)
- section headers with levels              -> an outline for the orchestrator (no second Docling run)
- tables with rows and columns              -> Blocks with table_id 'ocr<n>', row, col
A scan has no fonts, so size and bold are measured from the ink of each line (see _measure). Docling's heading
levels need font information a scan doesn't have: numbered headings get the depth of their number, unnumbered
ones the rank of their measured style (_relevel). The Arabic model drops or garbles clause numbers, so the
first and last word of each Arabic line are read again with the Latin model (_recover_numbers).

Script: RapidOCR reads one script per model. 'en' selects PP-OCRv6, one model for Latin-script languages
(English, French, German, Spanish, ...) and Chinese / Japanese; 'arabic' selects the Arabic PP-OCRv5 model (it
reads Latin letters and digits too). The first pages are read with the Arabic model and the share of Arabic
letters decides (UC108_OCR_LANG overrides: 'arabic' / 'en').
Backend: ONNX runtime (RapidOCR's PyTorch Arabic model ships with a character list that doesn't fit it).

    from ocr_reader import read_scanned
    blocks, outline, info = read_scanned("scan.pdf")                 # every page
    blocks, outline, info = read_scanned("mixed.pdf", pages=[4, 5])  # only the scanned pages of a digital PDF
"""
import hashlib
import json
import os
import re
from statistics import median

import pymupdf

from reading.blocks import Block

ARABIC_LETTER = re.compile(r"[؀-ۿ]")
LATIN_LETTER = re.compile(r"[A-Za-zÀ-ɏ]")
TEXT_LABELS = {"text", "section_header", "title", "list_item", "caption", "footnote", "formula", "code",
               "page_header", "page_footer", "checkbox_selected", "checkbox_unselected", "key_value_region"}
BOLD_STROKE = 1.25              # strokes 25% thicker (for their size) than the document's usual line: bold

# OCR'd lines: spaces OCR missed taken from the page's text layer, wrapped headings joined, a number beside a
# text region kept on its row. UC108_OCR_FIXES=0 switches these off.
OCR_FIXES = os.environ.get("UC108_OCR_FIXES", "1") != "0"
CACHE_VERSION = 2              # raise when what is cached changes (2: recovered numbers kept at their end)
_converters = {}


def _converter(lang):
    if lang not in _converters:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (HeadingHierarchyOptions, LayoutObjectDetectionOptions,
                                                        PdfPipelineOptions, RapidOcrOptions)
        from docling.document_converter import DocumentConverter, PdfFormatOption
        o = PdfPipelineOptions()
        o.do_ocr = True
        o.ocr_options = RapidOcrOptions(lang=[lang], backend="onnxruntime", force_full_page_ocr=True,
                                        use_cls=False)   # the line-angle classifier flips upright lines: garbage
        o.layout_options = LayoutObjectDetectionOptions.from_preset("layout_egret_large")
        o.heading_hierarchy_options = HeadingHierarchyOptions(enabled=True)
        o.do_table_structure = True                       # scans have no other source of tables
        o.generate_parsed_pages = True                    # keeps the OCR text lines and their boxes
        from docling.datamodel.accelerator_options import AcceleratorOptions
        # 4 threads: the OCR engine runs its own threads too, and more for Docling makes them compete
        # (measured on 14 cores: 2 -> 19.5 s/page, 4 -> 9.1, 6 -> 11.5, 14 -> 16.1)
        o.accelerator_options = AcceleratorOptions(num_threads=int(os.environ.get("UC108_OCR_THREADS", "4")),
                                                   device="cpu")
        _converters[lang] = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=o)})
    return _converters[lang]


def unplaced(page, text, min_letters=200, share=0.5):
    """True when most of a page's text can't be placed: PyMuPDF gives it as plain text but as empty blocks in its
    positioned output (a font whose glyph boxes it can't work out), so the PDF reader would lose it. Seen in NCA
    and MoE files; 66 of 3,492 pages of 115 regulator PDFs, every one losing real text."""
    letters = sum(c.isalpha() for c in text)
    if letters < min_letters:
        return False
    placed = sum(c.isalpha() for b in page.get_text("dict")["blocks"] if b["type"] == 0
                 for line in b["lines"] for s in line["spans"] for c in s["text"])
    return placed < share * letters


def scanned_pages(doc, min_chars=50):
    """Pages to read by OCR: (almost) no text and a picture over most of the page (a scan, even inside a digital
    PDF), a text layer that isn't words (a font without a Unicode map, a bad OCR layer: languages.unreadable), or
    text the reader can't place on the page (unplaced)."""
    from core.languages import unreadable
    out = []
    for page in doc:
        text = page.get_text()
        if unreadable(text) or unplaced(page, text):
            out.append(page.number + 1)
            continue
        if len(text.strip()) >= min_chars:
            continue
        area = page.rect.width * page.rect.height
        covered = sum((i["bbox"][2] - i["bbox"][0]) * (i["bbox"][3] - i["bbox"][1]) for i in page.get_image_info())
        if covered >= 0.5 * area:
            out.append(page.number + 1)
    return out


def _runs(pages):
    """[1, 2, 3, 7, 8] -> [(1, 3), (7, 8)]: Docling converts one page range at a time."""
    runs = []
    for p in sorted(pages):
        if runs and p == runs[-1][1] + 1:
            runs[-1][1] = p
        else:
            runs.append([p, p])
    return [tuple(r) for r in runs]


def detect_script(path, pages):
    """'arabic' or 'en', from the first scanned page(s) read with the Arabic model alone (it reads Latin letters
    too); about 2 s instead of a full Docling run."""
    forced = os.environ.get("UC108_OCR_LANG")
    if forced:
        return forced
    import numpy as np
    doc, text = pymupdf.open(path), ""
    for page_no in sorted(pages)[:3]:                    # a cover can be nearly empty: read on until there's text
        pix = doc[page_no - 1].get_pixmap(dpi=150)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[:, :pix.width * pix.n]
        img = img.reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
        text += " " + " ".join(_arabic_reader()(img, use_cls=False).txts or [])
        if len(ARABIC_LETTER.findall(text)) + len(LATIN_LETTER.findall(text)) >= 200:
            break
    arabic, latin = len(ARABIC_LETTER.findall(text)), len(LATIN_LETTER.findall(text))
    return "arabic" if arabic >= 0.3 * max(arabic + latin, 1) else "en"


def _arabic_reader():
    """RapidOCR alone (no layout model), Arabic recognition: enough to tell Arabic pages from Latin ones."""
    if "arabic" not in _latin:
        from rapidocr import RapidOCR
        from rapidocr.utils.typings import EngineType, LangRec, ModelType, OCRVersion
        e = EngineType.ONNXRUNTIME
        _latin["arabic"] = RapidOCR(params={"Det.engine_type": e, "Cls.engine_type": e, "Rec.engine_type": e,
                                            "Rec.lang_type": LangRec.ARABIC, "Rec.ocr_version": OCRVersion.PPOCRV5,
                                            "Rec.model_type": ModelType.MOBILE, "Det.ocr_version": OCRVersion.PPOCRV6})
    return _latin["arabic"]


def _top_left(bbox, height):
    """Docling item boxes have the origin bottom-left; ours (PyMuPDF) top-left."""
    b = bbox.to_top_left_origin(page_height=height)
    return b.l, b.t, b.r, b.b


def _inside(box, area, tol=2):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return area[0] - tol <= cx <= area[2] + tol and area[1] - tol <= cy <= area[3] + tol


def _measure(page, box, rtl=False, dpi=200, band=0.35):
    """(font size in points, stroke measure) of one line, from its pixels; None when there's no ink.
    Latin: the main band is the rows holding at least `band` of the densest row's ink: the x-height for lower
    case (about half the font size), cap height for capitals; stroke = mean dark run across it / its height.
    Arabic has no x-height (a thick baseline band, letters above and below it): size = twice the height from the
    top of the tall letters to the baseline, stroke = mean dark run across all rows (bold is compared within
    one document, where sizes are close)."""
    import numpy as np
    rect = pymupdf.Rect(box) & page.rect
    if rect.is_empty or rect.width < 2 or rect.height < 2:
        return None
    pix = page.get_pixmap(clip=rect, dpi=dpi, colorspace=pymupdf.csGRAY)
    dark = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[:, :pix.width] < 128
    ink_rows = dark.sum(axis=1)
    if not ink_rows.any():
        return None
    if rtl:
        # size: from the top of the tall letters (alef, lam: in nearly every Arabic line) down to the baseline
        # (the densest row), about half the font size
        base = int(ink_rows.argmax())
        top = int(np.where(ink_rows >= 0.02 * ink_rows.max())[0][0])
        edges = np.diff(np.pad(dark.astype(np.int8), ((0, 0), (1, 1))), axis=1)
        runs = np.where(edges == -1)[1] - np.where(edges == 1)[1]
        size = round(4 * (base - top) * 72 / dpi) / 2 if base - top >= 4 else None
        return size, float(runs.mean()) if runs.size else 0.0
    core = dark[ink_rows >= band * ink_rows.max()]
    edges = np.diff(np.pad(core.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    runs = (np.where(edges == -1)[1] - np.where(edges == 1)[1])
    height = len(core)
    return round(2 * height * 72 / dpi) * 1.0, float(runs.mean()) / height if runs.size else 0.0


def _text_layer(pdf_page):
    """(letters, spaced) of a page's text layer: its letters and digits (folded), and for each whether a space comes
    before it. A line break doesn't count: these layers break inside words ('re' / 'covery')."""
    letters, spaced, gap = [], [], False
    for ch in pdf_page.get_text():
        if ch.isalnum():
            letters.append(ch.casefold())
            spaced.append(gap)
            gap = False
        elif ch in "  	":
            gap = True
    return "".join(letters), spaced


def respace(text, layer, start=0, min_letters=8):
    """An OCR line with the spaces the page's text layer has and OCR missed ('Documentedplan' -> 'Documented plan').
    Only spaces are added, between two letters the layer separates; the line's own characters stay. Returns
    (text, where the next line's search starts)."""
    letters, spaced = layer
    key = "".join(ch.casefold() for ch in text if ch.isalnum())
    if len(key) < min_letters:
        return text, start
    at = letters.find(key, start)
    if at < 0:
        at = letters.find(key)                      # lines can come in another order than the layer's
    if at < 0:
        return text, start
    out, k, last = [], 0, None
    for ch in text:
        if ch.isalnum():
            if k and spaced[at + k] and last is not None and last.isalnum():
                out.append(" ")
            k += 1
        out.append(ch)
        last = ch
    return "".join(out), at + len(key)


def _rows(lines, rtl):
    """OCR lines on the same visual row inside one layout item become one row (cells split at wide gaps)."""
    rows = []
    for box, text, conf in sorted(lines, key=lambda l: (round(l[0][1]), l[0][0])):
        last = rows[-1] if rows else None
        if last and min(last[0][3], box[3]) - max(last[0][1], box[1]) > 0.5 * min(box[3] - box[1], last[0][3] - last[0][1]):
            last[1].append((box, text))
            x0, y0, x1, y1 = last[0]
            last[0] = (min(x0, box[0]), min(y0, box[1]), max(x1, box[2]), max(y1, box[3]))
            last[2].append(conf)
        else:
            rows.append([box, [(box, text)], [conf]])
    out = []
    for box, parts, confs in rows:
        parts.sort(key=lambda p: -p[0][0] if rtl else p[0][0])     # Arabic rows read right to left
        out.append((box, " ".join(t for _, t in parts), min(confs)))
    return out


def _join_wrapped(rows):
    """Rows of one heading item: a row starting in lower case continues the row above ('... for the organization's
    social' / 'media accounts.')."""
    out = []
    for box, text, conf in rows:
        if out and text[:1].islower():
            pbox, ptext, pconf = out[-1]
            out[-1] = ((min(pbox[0], box[0]), min(pbox[1], box[1]), max(pbox[2], box[2]), max(pbox[3], box[3])),
                       ptext + " " + text, min(pconf, conf))
        else:
            out.append((box, text, conf))
    return out


def _cache_path(path, pages):
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    folder = os.environ.get("UC108_OCR_CACHE") or os.path.join(os.environ.get("UC108_STORAGE", "storage"), "ocr_cache")
    pages = None if pages is None else "-".join(map(str, pages))
    if pages and len(pages) > 40:                         # long page lists: a short code, under Windows' path limit
        pages = "p" + hashlib.sha256(pages.encode("ascii")).hexdigest()[:16]
    key = digest if pages is None else digest + "_" + pages
    return os.path.join(folder, f"{key}.v{CACHE_VERSION}.json")


def _convert(path, pages, lang):
    """Docling result -> plain lists (cached): per page its lines, layout items and tables; and the headers."""
    from docling_core.types.doc import SectionHeaderItem, TableItem, TitleItem
    out = {"lang": lang, "pages": {}, "headings": []}
    for first, last in _runs(pages):
        res = _converter(lang).convert(path, page_range=(first, last))
        for p in res.pages:
            h = p.size.height
            lines = [((c.rect.to_bounding_box().l, c.rect.to_bounding_box().t, c.rect.to_bounding_box().r,
                       c.rect.to_bounding_box().b), c.text.strip(), round(c.confidence or 0, 3))
                     for c in (p.parsed_page.textline_cells if p.parsed_page else []) if c.text.strip()]
            out["pages"][str(p.page_no)] = {"height": h, "lines": lines, "items": [], "tables": []}
        doc = res.document
        from docling_core.types.doc import ContentLayer
        for item, _ in doc.iterate_items(included_content_layers=set(ContentLayer)):
            if not getattr(item, "prov", None):
                continue
            prov = item.prov[0]
            page = out["pages"].get(str(prov.page_no))
            if page is None:
                continue
            box = _top_left(prov.bbox, page["height"])
            label = str(getattr(item.label, "value", item.label))
            page["items"].append((label, box))
            if isinstance(item, TableItem):
                cells = [(c.text, c.start_row_offset_idx, c.start_col_offset_idx,
                          _top_left(c.bbox, page["height"]) if c.bbox else None) for c in item.data.table_cells]
                page["tables"].append({"box": box, "cells": cells})
            elif isinstance(item, (TitleItem, SectionHeaderItem)):
                out["headings"].append((0 if isinstance(item, TitleItem) else item.level, item.text, prov.page_no))
    if lang == "arabic":
        _recover_numbers(path, out)
    return out


CLAUSE_NO = r"\(?\d{1,3}(?:[.\-]\d{1,3})*[.)]?"
LEADING_NO = re.compile(r"^\s*[\d.\-()]*\s*")
GLUED_NO = re.compile(r"^(\s*\d{1,3}(?:[.\-]\d{1,3})*[.)]?)(?=[؀-ۿ])")
_latin = {}


def _latin_reader():
    """RapidOCR recognition only, PP-OCRv6 (reads digits well; the Arabic model drops or garbles clause numbers)."""
    if "ocr" not in _latin:
        from rapidocr import RapidOCR
        from rapidocr.utils.typings import EngineType, LangRec, OCRVersion
        e = EngineType.ONNXRUNTIME
        _latin["ocr"] = RapidOCR(params={"Det.engine_type": e, "Cls.engine_type": e, "Rec.engine_type": e,
                                         "Rec.lang_type": LangRec.EN, "Rec.ocr_version": OCRVersion.PPOCRV6,
                                         "Det.ocr_version": OCRVersion.PPOCRV6})
    return _latin["ocr"]


def _end_words(pdf_page, box, dpi=200):
    """Images of the first and last word of a line, [('left', image), ('right', image)]: a clause number sits at
    one end (the right in a right-to-left paragraph, the left in a left-to-right one; 'مادة (1)' ends with it). Words are split at gaps in the ink wider than a
    fifth of the line height; the search reaches a little past the box, which can stop short of the number."""
    import numpy as np
    h = box[3] - box[1]
    rect = pymupdf.Rect(box[0] - 3 * h, box[1] - 1, box[2] + 3 * h, box[3] + 1) & pdf_page.rect
    if rect.is_empty:
        return []
    pix = pdf_page.get_pixmap(clip=rect, dpi=dpi)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[:, :pix.width * pix.n]
    img = img.reshape(pix.height, pix.width, pix.n)[:, :, :3]
    cols = np.where((img.min(axis=2) < 128).any(axis=0))[0]
    if not cols.size:
        return []
    breaks = np.where(np.diff(cols) > max(3, int(0.2 * pix.height)))[0]
    starts = [cols[0]] + [cols[i + 1] for i in breaks]
    ends = [cols[i] for i in breaks] + [cols[-1]]
    pad = 6
    return [(side, np.ascontiguousarray(img[:, max(a - pad, 0):b + pad + 1]))
            for side, (a, b) in (("left", (starts[0], ends[0])), ("right", (starts[-1], ends[-1])))
            if b - a <= 4 * pix.height]                  # a number is short


def _recover_numbers(path, out):
    """Arabic lines: the Arabic model drops or garbles clause numbers ('1.2 الضوابط' read as '.1الضوابط'). The
    words at both ends of the line are read again on their own with the Latin model; when one is a clause
    number the Arabic reading lacks, it's put back where it was read: the right end of a right-to-left line is
    its start ('1.2 الضوابط'), the left end its end ('مادة (1)'). In right-to-left text a number's final dot is
    drawn on its left: '.1' on the page is '1.'."""
    doc = pymupdf.open(path)
    number_only = re.compile(r"(\.?)(\(?\d{1,3}(?:[.\-]\d{1,3})*\)?)(\.?)")
    for page_no, page in out["pages"].items():
        pdf_page = doc[int(page_no) - 1]
        fixed = []
        for box, text, conf in page["lines"]:
            if ARABIC_LETTER.search(text) and re.match(r"^\s*[\d.\-()]*\s*[؀-ۿ]", text):
                m = side = None
                for side, word in reversed(_end_words(pdf_page, box)):  # right end first: right-to-left text
                    latin = (_latin_reader()(word, use_det=False, use_cls=False).txts or [""])[0]
                    m = number_only.fullmatch(latin.replace(" ", ""))
                    if m:
                        break
                if m and side == "right":
                    number = m.group(2) + (m.group(1) or m.group(3))
                    if not text.lstrip().startswith(number):
                        text = number + " " + LEADING_NO.sub("", text, count=1)
                elif m and not re.search(r"[\d٠-٩]", text):           # the word's number, lost by the Arabic model
                    text = text.rstrip() + " " + m.group(2)
                text = GLUED_NO.sub(lambda g: g.group(1) + " ", text)                 # '1.1المتطلبات' -> '1.1 المتطلبات'
            fixed.append((box, text, conf))
        page["lines"] = fixed


def read_scanned(path, pages=None):
    """Blocks for the scanned pages (all pages when pages is None), the Docling outline [(level, text, page)] and
    info {'pages', 'lang', 'confidence'} (mean OCR confidence of the lines)."""
    doc = pymupdf.open(path)
    todo = pages or list(range(1, len(doc) + 1))
    cached = _cache_path(path, pages)
    if os.path.exists(cached):
        data = json.load(open(cached, encoding="utf-8"))
    else:
        data = _convert(path, todo, detect_script(path, todo))
        os.makedirs(os.path.dirname(cached), exist_ok=True)
        with open(cached, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    rtl = data["lang"] == "arabic"

    blocks, strokes, confs, table_no = [], [], [], 0
    for page_no in sorted(data["pages"], key=int):
        page = data["pages"][page_no]
        pdf_page = doc[int(page_no) - 1]
        items = [(label, tuple(box)) for label, box in page["items"]]
        tables = page["tables"]
        rows = []                                   # (item rank, y, x, Block)
        lines = [(tuple(b), t, c) for b, t, c in page["lines"]
                 if not any(_inside(b, tuple(tb["box"])) for tb in tables)]
        if OCR_FIXES and not rtl:                     # a digital page OCR'd (text it can't place): its layer's spaces
            layer, at = _text_layer(pdf_page), 0
            if layer[0]:
                fixed = []
                for b, t, c in sorted(lines, key=lambda line: (line[0][1], line[0][0])):
                    t, at = respace(t, layer, at)
                    fixed.append((b, t, c))
                lines = fixed
        by_item = {}
        for line in lines:
            rank = next((i for i, (label, box) in enumerate(items) if label in TEXT_LABELS and _inside(line[0], box)),
                        None)
            if rank is None and OCR_FIXES:          # beside a text region on its row (a control number): that region
                rank = next((i for i, (label, box) in enumerate(items) if label in TEXT_LABELS
                             and min(box[3], line[0][3]) - max(box[1], line[0][1]) > 0.5 * (line[0][3] - line[0][1])
                             and line[0][2] <= box[0] + 2), None)
            if rank is None:                        # outside every text region: place it among them by height
                rank = sum(1 for _, box in items if box[1] <= line[0][1]) - 0.5
            by_item.setdefault(rank, []).append(line)
        for rank, item_lines in by_item.items():
            label = items[rank][0] if isinstance(rank, int) else None
            item_rows = _rows(item_lines, rtl)
            if OCR_FIXES and label in ("section_header", "title"):      # a heading wrapped onto a second line stays one heading
                item_rows = _join_wrapped(item_rows)
            for box, text, conf in item_rows:
                b = Block(text=" ".join(text.split()), page=int(page_no), order=0,
                          font_size=None, is_bold=False, ocr=True,
                          x0=round(box[0], 1), y0=round(box[1], 1), x1=round(box[2], 1), y1=round(box[3], 1))
                b.rich = b.text
                m = _measure(pdf_page, box, rtl)
                if m:
                    b.font_size = m[0]
                    strokes.append((b, m[1]))
                confs.append(conf)
                rows.append((rank, box[1], -box[0] if rtl else box[0], b))
        for t in tables:
            rank = next((i for i, (label, box) in enumerate(items) if label == "table" and box == tuple(t["box"])), 0)
            for text, r, c, cbox in t["cells"]:
                if not text.strip():
                    continue
                box = tuple(cbox) if cbox else tuple(t["box"])
                b = Block(text=" ".join(text.split()), page=int(page_no), order=0, is_bold=False,
                          font_size=None, x0=round(box[0], 1), y0=round(box[1], 1), x1=round(box[2], 1),
                          y1=round(box[3], 1), table_id=f"ocr{table_no}", row=r, col=c)
                b.rich = b.text
                rows.append((rank, box[1], -box[0] if rtl else box[0], b))
            table_no += 1
        rows.sort(key=lambda r: (r[0], r[1], r[2]))
        blocks.extend(b for *_, b in rows)

    # bold: strokes clearly thicker than the document's usual line
    usual = median(s for _, s in strokes) if strokes else None
    for b, s in strokes:
        b.is_bold = bool(usual and s >= BOLD_STROKE * usual)
    sizes = [b.font_size for b in blocks if b.font_size]
    body = median(sizes) if sizes else 10
    for b in blocks:
        # table cells and lines that couldn't be measured: body size. Within 10% of the body size is the body
        # size: measuring wobbles that much, and a heading must not look like a smaller footnote line
        if b.font_size is None or 0.9 * body <= b.font_size <= 1.1 * body:
            b.font_size = body
    _mark_contents(blocks)
    for i, b in enumerate(blocks):
        b.order = i
    info = {"pages": len(data["pages"]), "lang": data["lang"],
            "confidence": round(sum(confs) / len(confs), 3) if confs else 0.0}
    return blocks, _relevel(_trim_to_lines([tuple(h) for h in data["headings"]], blocks), blocks), info


def _trim_to_lines(outline, blocks):
    """Docling sometimes joins a heading and the line below it ('Roles and Responsibilities 3. The Bank shall
    ...'): an entry that isn't a line of its own but starts with one becomes that line."""
    def norm(t):
        return " ".join(t.split()).lower()
    lines = {}
    for b in blocks:
        lines.setdefault(b.page, []).append(norm(b.text))
    out = []
    for level, text, page in outline:
        t = norm(text)
        on_page = lines.get(page, [])
        if t not in on_page:
            starts = [l for l in on_page if len(l) >= 3 and t.startswith(l + " ")]
            if starts:
                text = max(starts, key=len)
        out.append((level, text, page))
    return out


PAGE_AT_END = re.compile(r"\S.*\s\.?\s*(\d{1,4})$")


def _mark_contents(blocks, min_lines=2):
    """A contents page in a scan: OCR doesn't keep the dot leaders the cleaning step looks for. On a page with a
    contents title ('Table of contents', 'Table des matières', 'المحتويات'), the lines after it that end in a
    page number are contents entries (marked 'toc', like the cleaning step does)."""
    from reading.cleaning import TOC_TITLE
    by_page = {}
    for b in blocks:
        by_page.setdefault(b.page, []).append(b)
    for page_blocks in by_page.values():
        title = next((i for i, b in enumerate(page_blocks) if TOC_TITLE.fullmatch(b.text.strip(" .:"))), None)
        if title is None:
            continue
        entries = [b for b in page_blocks[title + 1:] if b.table_id is None and PAGE_AT_END.match(b.text)]
        if len(entries) >= min_lines:
            for b in [page_blocks[title]] + entries:
                b.role, b.noise_reason = "noise", "toc"


NUMBERED = re.compile(r"^\s*(?:[A-Za-z]{1,6}-)?\d+(?:[.\-]\d+)*[.)]?\s|^\s*(?:[IVX]|[IVXLC]{2,})[.)]\s")   # 'C.' alone: a letter


def _relevel(outline, blocks):
    """Docling's levels need font information a scan doesn't have. Titles (level 0) stay.
    - Mostly numbered headings: the number's depth is the level ('OM-1.2' -> 2, 'Chapitre 1' -> 1, '1-2-1' -> 3,
      our parser in headings.py); unnumbered ones are level 1.
    - Mostly unnumbered: levels from the measured style, the biggest style first, bold before regular."""
    from reading.headings import heading_number

    def norm(t):
        return " ".join(t.split()).lower()
    by_text = {}
    for b in blocks:
        by_text.setdefault((b.page, norm(b.text)), b)
    heads = [h for h in outline if h[0] != 0]
    plain = [h for h in heads if not NUMBERED.match(h[1]) and not heading_number(h[1])]
    if not heads:
        return outline
    if len(plain) < 0.5 * len(heads):
        def depth(h):
            n = heading_number(h[1])
            return n.count(".") + 1 if n else 1
        return [h if h[0] == 0 else (depth(h), h[1], h[2]) for h in outline]
    style = {}
    for h in plain:
        b = by_text.get((h[2], norm(h[1])))
        if b is not None:
            style[h] = (b.font_size or 0, bool(b.is_bold))
    # measured sizes wobble a little: sizes within 10% of a bigger one count as that size
    sizes = []
    for size in sorted({s for s, _ in style.values()}, reverse=True):
        if not sizes or size < 0.9 * sizes[-1]:
            sizes.append(size)
    style = {h: (min(g for g in sizes if g >= s), bold) for h, (s, bold) in style.items()}
    ranks = sorted(set(style.values()), key=lambda s: (-s[0], not s[1]))
    return [(ranks.index(style[h]) + 1 if h in style else h[0], h[1], h[2]) if h in plain else h for h in outline]


# ---------------------------------------------------------------- pictures inside digital pages

FIGURE_DPI = 200                  # PDF figures are rendered again at this resolution for OCR
TABLE_SHARE = 0.4                 # a table covering this much of a picture: the picture is a table


def read_figure(data, lang, page_rect=None):
    """Text in one picture (a table pasted as a screenshot, a diagram, a cover banner), cached by its bytes:
    {'table': [[cell, ...], ...]} when Docling finds a table filling most of the picture, else
    {'lines': [line, ...]}; None when there's no text. The picture becomes a one-page PDF so it goes through the
    same Docling run (layout + TableFormer + RapidOCR) as scanned pages."""
    import tempfile
    digest = hashlib.sha256(data).hexdigest()
    folder = os.environ.get("UC108_OCR_CACHE") or os.path.join(os.environ.get("UC108_STORAGE", "storage"), "ocr_cache")
    cached = os.path.join(folder, f"fig_{digest}_{lang}.json")
    if os.path.exists(cached):
        return json.load(open(cached, encoding="utf-8"))["result"]
    from docling_core.types.doc import TableItem
    pix = pymupdf.Pixmap(data)
    w, h = pix.width * 72 / FIGURE_DPI, pix.height * 72 / FIGURE_DPI
    with tempfile.TemporaryDirectory(prefix="uc108_fig_", ignore_cleanup_errors=True) as work:   # removed after
        tmp = os.path.join(work, "figure.pdf")
        doc = pymupdf.open()
        doc.new_page(width=w, height=h).insert_image(pymupdf.Rect(0, 0, w, h), stream=data)
        doc.save(tmp)
        doc.close()
        res = _converter(lang).convert(tmp)
    page = res.pages[0] if res.pages else None
    lines = [((c.rect.to_bounding_box().l, c.rect.to_bounding_box().t, c.rect.to_bounding_box().r,
               c.rect.to_bounding_box().b), c.text.strip(), c.confidence or 0)
             for c in (page.parsed_page.textline_cells if page and page.parsed_page else []) if c.text.strip()]
    result = None
    for item, _ in res.document.iterate_items():
        if isinstance(item, TableItem) and item.prov and item.data.num_rows >= 2 and item.data.num_cols >= 2:
            box = item.prov[0].bbox
            if abs((box.r - box.l) * (box.t - box.b)) >= TABLE_SHARE * w * h:
                grid = [["" for _ in range(item.data.num_cols)] for _ in range(item.data.num_rows)]
                for c in item.data.table_cells:
                    grid[c.start_row_offset_idx][c.start_col_offset_idx] = " ".join(c.text.split())
                result = {"table": grid}
                break
    if result is None and lines:
        result = {"lines": [t for _, t, _ in _rows(lines, lang == "arabic")]}
    os.makedirs(folder, exist_ok=True)
    with open(cached, "w", encoding="utf-8") as f:
        json.dump({"result": result}, f, ensure_ascii=False)
    return result


def read_figures(path, blocks, min_side=60):
    """OCR every figure of a digital document that cleaning kept (repeated logos are noise by now):
    - a table picture: its cells become table Blocks right after the picture (table_id 'fig<n>'), so the clause
      shows the picture and the table under it;
    - any other picture (diagram, chart, banner): its text goes on the picture's Block as image_text, not shown,
      but part of the clause's searchable text and offered to the cover-page details.
    Small pictures (icons, signatures under min_side points) are skipped. UC108_FIGURE_OCR=0 switches it off."""
    if os.environ.get("UC108_FIGURE_OCR", "1") == "0":
        return blocks
    # pictures the PDF reader made itself (drawn diagrams, colour tables) already carry their text
    figures = [b for b in blocks if b.image is not None and b.role != "noise" and not b.image_text]
    if not figures:
        return blocks
    text = " ".join(b.text for b in blocks if b.text)
    arabic, latin = len(ARABIC_LETTER.findall(text)), len(LATIN_LETTER.findall(text))
    lang = "arabic" if arabic >= 0.3 * max(arabic + latin, 1) else "en"
    from reading.headings import body_font_size
    body = body_font_size(blocks)
    pdf = pymupdf.open(path) if path.lower().endswith(".pdf") else None
    out, table_no = [], 0
    for b in blocks:
        out.append(b)
        if b.image is None or b.role == "noise" or b.image_text:
            continue
        if pdf is not None and b.page and b.x0 is not None:
            if min(b.x1 - b.x0, b.y1 - b.y0) < min_side:
                continue
            data = pdf[b.page - 1].get_pixmap(clip=pymupdf.Rect(b.x0, b.y0, b.x1, b.y1), dpi=FIGURE_DPI).tobytes("png")
        else:
            data = b.image
            try:
                pix = pymupdf.Pixmap(data)
            except Exception:                         # a format PyMuPDF can't read (EMF, WMF): leave it
                continue
            if min(pix.width, pix.height) < min_side * 96 / 72:
                continue
        try:
            result = read_figure(data, lang)
        except Exception:                             # one unreadable picture must not stop the document
            continue
        if not result:
            continue
        if "table" in result:
            for r, row in enumerate(result["table"]):
                for c, cell in enumerate(row):
                    if cell:
                        out.append(Block(text=cell, page=b.page, order=0, font_size=body, is_bold=False,
                                         x0=b.x0, y0=b.y0, x1=b.x1, y1=b.y1, table_id=f"fig{table_no}",
                                         row=r, col=c, rich=cell, source_idx=b.source_idx))
            table_no += 1
            b.image_hidden = True                     # the rebuilt table is shown; the picture stays stored
        else:
            b.image_text = "\n".join(result["lines"])
    for i, b in enumerate(out):
        b.order = i
    return out

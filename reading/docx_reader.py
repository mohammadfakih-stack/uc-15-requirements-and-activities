import re
from collections import defaultdict
from docx import Document
from lxml import etree
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.text.run import Run
from reading.blocks import Block
from reading.docx_numbering import Numbering
from reading.rich import to_markdown


def style_chain(style):
    """The style, then its parent style, then its parent... (Word style inheritance)."""
    while style is not None:
        yield style
        style = style.base_style


def default_font_size(doc, tag="w:sz"):
    """Document-wide default size from <w:docDefaults>, in points (tag w:szCs: complex-script size)."""
    sz = doc.styles.element.find(f"{qn('w:docDefaults')}/{qn('w:rPrDefault')}/{qn('w:rPr')}/{qn(tag)}")
    return int(sz.get(qn("w:val"))) / 2 if sz is not None else None  # stored in half-points


# Arabic / Hebrew runs are "complex script": Word keeps their size and bold in separate properties
# (w:szCs, w:bCs). Reading only w:sz / w:b makes Arabic headings look neither bigger nor bold.
RTL_LETTER = re.compile(r"[֐-׿؀-ۿݐ-ݿיִ-﷿ﹰ-﻿]")


def is_complex_script(run):
    rpr = run._r.rPr
    if rpr is not None and (rpr.find(qn("w:rtl")) is not None or rpr.find(qn("w:cs")) is not None):
        return True
    return bool(RTL_LETTER.search(run.text))


def _rpr_chain(run, para):
    """Run properties of the run, then of its character style, then of the paragraph style (and the styles
    each is based on)."""
    yield run._r.rPr
    try:
        char_style = run.style
    except (KeyError, ValueError):
        char_style = None
    if char_style is not None and char_style.name != "Default Paragraph Font":
        for st in style_chain(char_style):
            yield st.element.rPr
    for st in style_chain(para.style):
        yield st.element.rPr


def text_runs(para):
    """Runs with text, including runs inside hyperlinks (para.runs skips those, e.g. headings linked
    from a table of contents)."""
    out = []
    for item in para.iter_inner_content():
        for r in ([item] if isinstance(item, Run) else item.runs):
            if r.text.strip():
                out.append(r)
    return out


def _on(el):
    """Toggle property (<w:bCs/>, <w:bCs w:val="0"/>) -> True / False."""
    return el.get(qn("w:val"), "true").lower() not in ("0", "false", "off")


def run_font_size(run, para, doc_default, cs_default=None):
    if is_complex_script(run):
        for rpr in _rpr_chain(run, para):
            el = rpr.find(qn("w:szCs")) if rpr is not None else None
            if el is not None:
                return int(el.get(qn("w:val"))) / 2
        if cs_default is not None:
            return cs_default
    if run.font.size is not None:
        return run.font.size.pt
    for st in style_chain(para.style):
        if st.font.size is not None:
            return st.font.size.pt
    return doc_default


def run_is_bold(run, para):
    if is_complex_script(run):
        for rpr in _rpr_chain(run, para):
            el = rpr.find(qn("w:bCs")) if rpr is not None else None
            if el is not None:
                return _on(el)
    if run.bold is not None:
        return run.bold
    for st in style_chain(para.style):
        if st.font.bold is not None:
            return st.font.bold
    return False


def run_is_italic(run, para):
    if run.italic is not None:
        return run.italic
    for st in style_chain(para.style):
        if st.font.italic is not None:
            return st.font.italic
    return False


def rich_lines(para):
    """Markdown text of each line of the paragraph (Shift+Enter starts a new line), hyperlinks included."""
    lines = [[]]
    for item in para.iter_inner_content():
        runs = [item] if isinstance(item, Run) else list(item.runs)
        link = None if isinstance(item, Run) else hyperlink_target(item)
        for r in runs:
            for i, piece in enumerate(r.text.split("\n")):
                if i:
                    lines.append([])
                lines[-1].append((piece, run_is_bold(r, para), run_is_italic(r, para), link))
    return [to_markdown(line) for line in lines]


def hyperlink_target(hyperlink):
    """Real target of a Word hyperlink: web/email address, or '#bookmark' for a link inside the document."""
    if hyperlink.address:
        return hyperlink.address + (f"#{hyperlink.fragment}" if hyperlink.fragment else "")
    return f"#{hyperlink.fragment}" if hyperlink.fragment else None


EMU_PER_PT = 12700
VML_IMAGE = "{urn:schemas-microsoft-com:vml}imagedata"
DIAGRAM = "http://schemas.openxmlformats.org/drawingml/2006/diagram"


def paragraph_images(para, min_w=40, min_h=30):
    """Pictures inside the paragraph (inline or anchored), big enough to be figures:
    [(bytes, ext), ...]. Small icons (bullets, symbols) are left out."""
    out = []
    for drawing in para._p.iter(qn("w:drawing")):
        extent = next(drawing.iter(qn("wp:extent")), None)
        if extent is not None:
            w = int(extent.get("cx", 0)) / EMU_PER_PT
            h = int(extent.get("cy", 0)) / EMU_PER_PT
            if w < min_w or h < min_h:
                continue
        for blip in drawing.iter(qn("a:blip")):
            rid = blip.get(qn("r:embed"))
            if rid and rid in para.part.related_parts:
                image_part = para.part.related_parts[rid]
                ext = image_part.partname.ext or "png"
                out.append((image_part.blob, ext))
    for data in para._p.iter(VML_IMAGE):          # older Word files: VML pictures (a Fallback copy is a duplicate)
        if any(a.tag == FALLBACK for a in data.iterancestors()):
            continue
        shape = data.getparent()
        size = dict(re.findall(r"(width|height)\s*:\s*([\d.]+)pt", shape.get("style", "") if shape is not None else ""))
        if size and (float(size.get("width", min_w)) < min_w or float(size.get("height", min_h)) < min_h):
            continue
        rid = data.get(qn("r:id"))
        if rid and rid in para.part.related_parts:
            image_part = para.part.related_parts[rid]
            out.append((image_part.blob, image_part.partname.ext or "png"))
    return out


def diagram_texts(para):
    """SmartArt in the paragraph (org charts, process diagrams): the text of its boxes, one line per box, in the
    diagram's own order. Word keeps it in a separate part, so the paragraph's text doesn't have it."""
    out = []
    for gd in para._p.iter(qn("a:graphicData")):
        if gd.get("uri") != DIAGRAM or any(a.tag == FALLBACK for a in gd.iterancestors()):
            continue
        ids = gd.find(qn("dgm:relIds"))
        part = para.part.related_parts.get(ids.get(qn("r:dm"))) if ids is not None else None
        if part is None:
            continue
        try:
            root = etree.fromstring(part.blob)
        except etree.XMLSyntaxError:
            continue
        lines = []
        for pt in root.iter(qn("dgm:pt")):
            if pt.get("type", "node") != "node":           # connectors and layout points carry no text
                continue
            for p in pt.iter(qn("a:p")):
                text = "".join(t.text or "" for t in p.iter(qn("a:t"))).strip()
                if text:
                    lines.append(text)
        if lines:
            out.append("\n".join(lines))
    return out


def to_png(blocks):
    """EMF / WMF pictures (Visio org charts, old drawings) turned into PNG by LibreOffice, in one run, so they can be
    read and shown in a browser. Without LibreOffice they stay as they are."""
    vector = [b for b in blocks if b.image is not None and (b.image_ext or "").lower() in ("emf", "wmf")]
    if not vector:
        return
    try:
        from core import office
        done = office.convert({f"p{i}.{b.image_ext.lower()}": b.image for i, b in enumerate(vector)}, "png")
    except Exception:                               # not installed, timed out: keep the original pictures
        return
    for i, b in enumerate(vector):
        png = done.get(f"p{i}.{b.image_ext.lower()}")
        if png:
            b.image, b.image_ext = png, "png"


def outline_level(para):
    """Outline level from the paragraph itself, else from its style. 0 = Level 1."""
    candidates = [para._p.pPr] + [st.element.pPr for st in style_chain(para.style)]
    for pPr in candidates:
        if pPr is None:
            continue
        el = pPr.find(qn("w:outlineLvl"))
        if el is not None:
            val = int(el.get(qn("w:val")))
            return None if val == 9 else val  # 9 means "body text"
    for st in style_chain(para.style):
        m = re.fullmatch(r"heading\s*([1-9])", st.name or "", re.I)
        if m:
            return int(m.group(1)) - 1
    return None


def numbering(para):
    """(numId, ilvl) if the paragraph is auto-numbered, else (None, None).
    Numbering can be set on the paragraph itself or inherited from its style (e.g. 'List Number')."""
    candidates = [para._p.pPr] + [st.element.pPr for st in style_chain(para.style)]
    for pPr in candidates:
        if pPr is None or pPr.numPr is None:
            continue
        num_id = pPr.numPr.numId.val if pPr.numPr.numId is not None else None
        ilvl = pPr.numPr.ilvl.val if pPr.numPr.ilvl is not None else 0
        return num_id, ilvl
    return None, None

FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"


def text_box_paragraphs(para):
    """Paragraphs inside text boxes anchored in `para`. Word stores a text box twice (DrawingML in
    mc:Choice and an old VML copy in mc:Fallback); only the first is read, so the text isn't doubled."""
    for box in para._p.iter(qn("w:txbxContent")):
        if any(a.tag == FALLBACK for a in box.iterancestors()):
            continue
        for p in box.iter(qn("w:p")):
            if p.getparent() is box:                # nested text boxes are reached by the outer loop
                yield Paragraph(p, para._parent)


def cell_style(tc, spots):
    """{'bg': '#RRGGBB', 'rowspan': n, 'colspan': n} of a Word table cell, only what isn't plain (white, 1x1);
    None when nothing. Text colour is added per paragraph (run_colour)."""
    style = {}
    shd = tc.find(qn("w:tcPr") + "/" + qn("w:shd")) if tc.find(qn("w:tcPr")) is not None else None
    fill = shd.get(qn("w:fill")) if shd is not None else None
    if fill and fill.lower() not in ("auto", "ffffff") and re.fullmatch(r"[0-9A-Fa-f]{6}", fill):
        style["bg"] = "#" + fill.upper()
    rows, cols = len({r for r, _ in spots}), len({c for _, c in spots})
    if rows > 1:
        style["rowspan"] = rows
    if cols > 1:
        style["colspan"] = cols
    return style or None


def run_colour(runs):
    """Text colour of the first coloured run ('#RRGGBB'), None for automatic / black."""
    for run in runs:
        rpr = run._r.find(qn("w:rPr"))
        colour = rpr.find(qn("w:color")) if rpr is not None else None
        val = colour.get(qn("w:val")) if colour is not None else None
        if val and val.lower() not in ("auto", "000000") and re.fullmatch(r"[0-9A-Fa-f]{6}", val):
            return "#" + val.upper()
    return None


def body_paragraphs(doc):
    """Every paragraph in reading order, including paragraphs inside tables and text boxes (right after
    the paragraph they are anchored in). Yields (paragraph, table_id, row, col, cell_style); table fields are
    None outside tables. cell_style: shading colour and merged size of the cell (see cell_style)."""
    table_id = 0
    for item in doc.iter_inner_content():          # paragraphs and tables, in document order
        if isinstance(item, Paragraph):
            yield item, None, None, None, None
            for box_para in text_box_paragraphs(item):
                yield box_para, None, None, None, None
            continue
        seen = set()
        spots = defaultdict(set)                   # a merged cell appears at every grid spot it covers
        for r, row in enumerate(item.rows):
            for c, cell in enumerate(row.cells):
                spots[cell._tc].add((r, c))
        for r, row in enumerate(item.rows):
            for c, cell in enumerate(row.cells):
                if cell._tc in seen:               # a merged cell appears several times -> read once
                    continue
                seen.add(cell._tc)                 # keep the XML element itself: id() can be reused
                style = cell_style(cell._tc, spots[cell._tc])
                for para in cell.paragraphs:
                    yield para, table_id, r, c, style
                    for box_para in text_box_paragraphs(para):
                        yield box_para, table_id, r, c, style
        table_id += 1


UNWRAP = {qn("w:ins"), qn("w:moveTo"), qn("w:smartTag")}     # keep the content, drop the wrapper
REMOVE = {qn("w:del"), qn("w:moveFrom")}                        # tracked deletions


def accept_revisions(doc):
    """Read the document as if all tracked changes were accepted. python-docx only sees runs that are
    direct children of a paragraph, so text inside <w:ins> (tracked insertions) was silently lost."""
    body = doc.element.body
    for el in [e for e in body.iter() if e.tag in REMOVE]:
        el.getparent().remove(el)
    for el in [e for e in body.iter() if e.tag in UNWRAP]:
        parent = el.getparent()
        index = parent.index(el)
        for child in list(el):
            parent.insert(index, child)
            index += 1
        parent.remove(el)


SDT, SDT_CONTENT = qn("w:sdt"), qn("w:sdtContent")


def unwrap_content_controls(doc):
    """Word content controls (<w:sdt>: form fields, the table of contents, cover-page blocks) hold their text in
    <w:sdtContent>; python-docx skips them, so their text was lost. Put the content in the control's place,
    innermost first (controls can be nested)."""
    body = doc.element.body
    for sdt in reversed([e for e in body.iter() if e.tag == SDT]):
        parent = sdt.getparent()
        if parent is None:
            continue
        content = sdt.find(SDT_CONTENT)
        index = parent.index(sdt)
        for child in (list(content) if content is not None else []):
            parent.insert(index, child)
            index += 1
        parent.remove(sdt)


def read_docx(path):
    doc = Document(path)
    accept_revisions(doc)
    unwrap_content_controls(doc)
    doc_default, cs_default = default_font_size(doc), default_font_size(doc, "w:szCs")
    numbers = Numbering(doc)
    blocks, order = [], 0

    for idx, (para, table_id, row, col, style) in enumerate(body_paragraphs(doc)):
        label = numbers.label(para._p)            # every paragraph counts, empty ones too (like Word)
        images = paragraph_images(para)
        diagrams = diagram_texts(para)
        if not para.text.strip():
            for data, ext in images:
                blocks.append(Block(text="", page=None, order=order, source_idx=idx, table_id=table_id,
                                    row=row, col=col, image=data, image_ext=ext))
                order += 1
            for text in diagrams:                  # SmartArt: no picture, its text kept like a picture's
                blocks.append(Block(text="", page=None, order=order, source_idx=idx, table_id=table_id,
                                    row=row, col=col, image_text=text))
                order += 1
            continue
        runs = text_runs(para)
        sizes = [run_font_size(r, para, doc_default, cs_default) for r in runs]
        sizes = [s for s in sizes if s is not None]
        font_size = round(max(sizes), 1) if sizes else None
        is_bold = all(run_is_bold(r, para) for r in runs) if runs else False
        num_id, ilvl = numbering(para)
        if style is not None or (table_id is not None and run_colour(runs)):
            style = dict(style or {}, **({"color": run_colour(runs)} if run_colour(runs) else {}))

        lines = para.text.split("\n")
        rich = rich_lines(para)
        if len(rich) != len(lines):
            rich = lines

        # Shift+Enter inside a paragraph shows up as "\n" -> one Block per line
        for line, line_rich in zip(lines, rich):
            text = line.strip()
            if not text:
                continue
            if label:                              # Word's automatic number, shown before the first line
                text, line_rich = f"{label} {text}", f"{label} {line_rich.strip()}"
                label = ""
            blocks.append(Block(
                text=text,
                page=None,
                order=order,
                font_size=font_size,
                is_bold=is_bold,
                style_name=para.style.name if para.style is not None else None,
                outline_lvl=outline_level(para),
                num_id=num_id,
                ilvl=ilvl,
                source_idx=idx,
                table_id=table_id,
                row=row,
                col=col,
                rich=line_rich.strip() or text,
                cell_style=style or None,
            ))
            order += 1
        for data, ext in images:
            blocks.append(Block(text="", page=None, order=order, source_idx=idx, table_id=table_id,
                                row=row, col=col, image=data, image_ext=ext))
            order += 1
        for text in diagrams:
            blocks.append(Block(text="", page=None, order=order, source_idx=idx, table_id=table_id,
                                row=row, col=col, image_text=text))
            order += 1
    to_png(blocks)
    return blocks, []  # no bookmarks in DOCX; same return shape as read_pdf
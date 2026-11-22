"""Pipeline output -> rows for the `clauses` table (content JSON in reading order) and API responses."""
import os
import re

from reading.render import inline, is_table, table_rows

NUMBER = re.compile(r"^((?:[A-Za-z]{1,6}-)?\d+(?:\.\d+)*)\.?(?:\s|$)")


def clause_number(c):
    """'4.4.1' from '4.4.1' / '4.4 Legal background' / '4.1. Tech' / 'OM-1.1.5 ...'; None if unnumbered."""
    m = NUMBER.match(c.heading or "")
    return m.group(1) if m else None


def item_tree(c, parent_id=None):
    """Items of a clause under parent_id, each with its own sub-items."""
    out = []
    for it in c.items:
        if it.parent_item_id == parent_id:
            out.append({"key": it.id, "label": it.label, "text": it.text, "rich": it.rich or it.text,
                        "children": item_tree(c, it.id)})
    return out


def flatten_items(items):
    for it in items:
        yield it
        yield from flatten_items(it["children"])


def clause_content(c, image_files):
    """Ordered content of one clause. Consecutive top-level items become one 'items' list.
    image_files[i] = stored file name of the clause's i-th image."""
    content = []
    tops = {it["key"]: it for it in item_tree(c)}
    for kind, ref in c.content:
        if kind == "item":
            if not content or content[-1]["type"] != "items":
                content.append({"type": "items", "items": []})
            content[-1]["items"].append(tops[ref])
        elif kind == "image" and image_files[ref] is None:   # SmartArt: only its text, searchable, not shown
            if ref < len(c.image_texts) and c.image_texts[ref]:
                content.append({"type": "drawing", "ocr_text": c.image_texts[ref]})
        elif kind == "image":
            piece = {"type": "image", "file": image_files[ref]}
            ocr = c.image_texts[ref] if ref < len(c.image_texts) else None
            if ocr:
                piece["ocr_text"] = ocr                 # text read from the picture: searchable, not shown
            if ref < len(c.image_hidden) and c.image_hidden[ref]:
                piece["hidden"] = True                  # a table picture: the table rebuilt from it is shown instead
            content.append(piece)
        else:
            rich = (c.rich or c.text)[ref]
            if is_table(rich):
                header, rows = table_rows(rich)
                piece = {"type": "table", "text": c.text[ref], "rich": rich, "header": header, "rows": rows}
                styles = getattr(c, "table_styles", {}).get(ref)
                if styles:
                    # cell look: colours, merged cells; the first entry is the header row's
                    piece["header_styles"], piece["styles"] = styles[0], styles[1:]
                content.append(piece)
            else:
                content.append({"type": "paragraph", "text": c.text[ref], "rich": rich})
    return content


def plain_text(content):
    """Clause's own text without formatting: paragraphs, tables, items and text read from pictures, in order."""
    parts = []
    for piece in content:
        if piece["type"] in ("paragraph", "table"):
            parts.append(piece["text"])
        elif piece["type"] in ("image", "drawing") and piece.get("ocr_text"):
            parts.append(piece["ocr_text"])
        elif piece["type"] == "items":
            parts.extend(f'{"•" if it["label"].startswith("•") else it["label"]} {it["text"]}'   # '•3' is our id
                         for it in flatten_items(piece["items"]))
    return "\n".join(p for p in parts if p.strip())


def save_images(c, folder, prefix):
    """Write the clause's images to folder; returns their file names (relative to folder)."""
    names = []
    for i, (data, ext) in enumerate(c.images, 1):
        if data is None:                            # SmartArt: text only, no file
            names.append(None)
            continue
        name = f"{prefix}_{i}.{(ext or 'png').lower()}"
        with open(os.path.join(folder, name), "wb") as f:
            f.write(data)
        names.append(name)
    return names


def clause_rows(clauses, image_root, subdir):
    """Pipeline clauses -> list of dicts matching the `clauses` table (parent given as the pipeline id;
    the database layer turns it into clause_id). Images are saved into image_root/subdir and referenced
    in the content as 'subdir/c<seq>_<n>.png'."""
    folder = os.path.join(image_root, subdir)
    os.makedirs(folder, exist_ok=True)
    rows = []
    for seq, c in enumerate(clauses):
        names = save_images(c, folder, f"c{seq}")
        content = clause_content(c, [f"{subdir}/{n}" if n else None for n in names])
        rows.append({
            "key": c.id,
            "parent_key": c.parent_id,
            "seq": seq,
            "level": c.level,
            "number": clause_number(c),
            "heading": c.heading,
            "plain_text": plain_text(content),
            "content": content,
        })
    return rows


def _title_ended(line, following):
    """'CREDIT RISK POLICY' then 'RISK DEPARTMENT': the title stops at the document's type, unless the next line continues it."""
    ends = re.search(r"\b(polic(y|ies)|procedures?|standards?|guidelines?|framework|manual|charter)\s*$", line or "", re.I)
    return bool(ends) and not re.match(r"\s*(and|&|for|on|of|in|to)\b", following or "", re.I)


def document_title(blocks, file_name):
    """The heading recognised as the title, else Word's Title style, else the biggest text on the
    first page (PDF), else the file name."""
    for b in blocks:
        if b.noise_reason == "title" and b.text:
            return b.text
    for b in blocks:
        if b.text and b.style_name and b.style_name.lower() == "title":
            return b.text
    front = [b for b in blocks if b.page is None and b.noise_reason == "front_matter" and b.text and b.font_size]
    if front:                                           # Word: biggest line before the first heading
        return max(front, key=lambda b: b.font_size).text
    first_page = [b for b in blocks if b.page == 1 and b.text and b.font_size]
    if first_page:
        size = max(b.font_size for b in first_page)
        # the first run of consecutive lines in the biggest size and same boldness (a title over several
        # lines), not every line of that size: on a cover where everything is 12pt that's the whole page
        start = next(i for i, b in enumerate(first_page)
                     if (b.font_size >= 0.8 * size if b.ocr else b.font_size == size))
        run_ = [first_page[start]]
        for b in first_page[start + 1:]:
            # sizes measured from a scan wobble: a title line read by OCR may differ by up to 20%
            same_size = b.font_size >= 0.8 * size if b.ocr else b.font_size == size
            if not same_size or bool(b.is_bold) != bool(run_[0].is_bold) or _title_ended(run_[-1].text, b.text):
                break
            run_.append(b)
        title = " ".join(b.text for b in run_)
        # a numbered heading ('1. Introduction') means there is no cover title -> file name
        if 3 <= len(title) <= 300 and not NUMBER.match(title):
            return title
    return os.path.splitext(os.path.basename(file_name))[0]


# ---- for API responses: add ready-to-show HTML and image URLs --------------------------------------

def with_html(content, image_url):
    """Copy of stored content with 'html' on text pieces and 'url' on images, for the frontend."""
    out = []
    for piece in content:
        piece = dict(piece)
        if piece["type"] == "paragraph":
            piece["html"] = inline(piece.get("rich") or piece.get("text") or "")
        elif piece["type"] == "table":
            piece["header_html"] = [inline(c) for c in piece["header"]] if piece["header"] else None
            piece["rows_html"] = [[inline(c) for c in row] for row in piece["rows"]]
        elif piece["type"] == "items":
            piece["items"] = items_with_html(piece["items"])
        elif piece["type"] == "image":
            piece["url"] = image_url(piece["file"])
        out.append(piece)
    return out


def items_with_html(items):
    return [dict(it, html=inline(it.get("rich") or it.get("text") or ""), children=items_with_html(it["children"])) for it in items]


def nest(rows, image_url, changes=None):
    """Flat clause rows (with clause_id / parent_id) -> tree for the frontend.
    changes: {clause_id: 'same' / 'new'} against the previous version, if there is one."""
    by_id, roots = {}, []
    split_parents = {r.get("split_from") for r in rows if r.get("split_from")}
    for i, r in enumerate(rows):
        # a split can be undone when the clause right before it is the one it came from and no later
        # split was made from it (undo in reverse order)
        undo = bool(r.get("split_from")) and i > 0 and rows[i - 1]["clause_id"] == r["split_from"]             and r["clause_id"] not in split_parents
        node = {
            "clause_id": r["clause_id"],
            "seq": r["seq"],
            "level": r["level"],
            "number": r["number"],
            "heading": r["heading"],
            "plain_text": r["plain_text"],
            "content": with_html(r["content"], image_url),
            "review_status": r.get("review_status", "accepted"),
            "change": (changes or {}).get(r["clause_id"]),
            "can_unsplit": undo,
            "children": [],
        }
        by_id[r["clause_id"]] = node
        parent = by_id.get(r["parent_id"])
        (parent["children"] if parent else roots).append(node)
    return roots

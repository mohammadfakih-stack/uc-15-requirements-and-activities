from collections import defaultdict


def mark_pdf_tables(blocks, tol=4):
    """Borderless PDF tables: a table starts at a row holding several pieces of text (shares_row);
    its columns are where those pieces start. Following lines that start inside a column and don't
    run into the next column are cells of that column; a line in the first column starts a new row.
    A line left of the table, crossing a column boundary, or in a bigger font ends it."""
    content = [b for b in blocks if b.role is None and b.page is not None and b.x0 is not None
               and b.image is None and b.table_id is None]      # ruled tables are already marked
    by_page = defaultdict(list)
    for b in content:
        by_page[b.page].append(b)

    table_id, table = 0, None
    for b in content:
        if table is not None and not _fits(b, table, tol):
            table = None
        if table is None:
            if not b.shares_row:
                continue
            pieces = sorted((x for x in by_page[b.page] if abs(x.y0 - b.y0) <= 3), key=lambda x: x.x0)
            if len(pieces) < 2:
                continue
            table = {"id": table_id, "cols": [p.x0 for p in pieces], "row": -1, "size": b.font_size,
                     "label_bold": pieces[0].is_bold, "last_left": None}
            table_id += 1
        col = max(i for i, x in enumerate(table["cols"]) if x <= b.x0 + tol)
        if col == 0 and _new_row(b, table):
            table["row"] += 1
        if col == 0:
            table["last_left"] = b
        b.table_id, b.row, b.col = f"pdf{table['id']}", max(table["row"], 0), col

    rows_per_table, cols_per_table = defaultdict(set), defaultdict(set)
    for b in content:
        if b.table_id is not None:
            rows_per_table[b.table_id].add(b.row)
            cols_per_table[b.table_id].add(b.col)
    for b in content:
        if b.table_id is not None and (len(rows_per_table[b.table_id]) < 2 or len(cols_per_table[b.table_id]) < 2):
            b.table_id = b.row = b.col = None


def _fits(b, table, tol):
    cols = table["cols"]
    if b.x0 < cols[0] - tol:
        return False
    if b.font_size and table["size"] and b.font_size > table["size"] + 1:
        return False
    col = max(i for i, x in enumerate(cols) if x <= b.x0 + tol)
    return col == len(cols) - 1 or b.x1 <= cols[col + 1] + tol


def _new_row(b, table):
    """First-column line: continuation of the label above it only if it follows it tightly
    and doesn't look like a label (e.g. '(Children's Services and' under 'Caldicott Guardian')."""
    last = table["last_left"]
    if last is None or last.page != b.page:
        return True
    tight = b.y0 - last.y1 <= 2
    return not (tight and b.is_bold != table["label_bold"])

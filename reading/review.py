"""Clause edits from the review step: change paragraph wording, split a clause in two.
Works on stored clause content (list of pieces, see db/schema.sql); returns new content, never mutates."""
import re

from reading.serialize import NUMBER


def edit_paragraphs(content, paragraphs):
    """paragraphs: {piece index: new text}. Only 'paragraph' pieces can be edited; formatting of an
    edited paragraph is dropped (rich = plain text)."""
    out = [dict(p) for p in content]
    for index, text in paragraphs.items():
        if not 0 <= index < len(out) or out[index]["type"] != "paragraph":
            raise ValueError(f"Piece {index} is not a paragraph")
        text = text.strip()
        if not text:
            raise ValueError("A paragraph cannot be empty (drop the clause instead)")
        out[index] = {"type": "paragraph", "text": text, "rich": text}
    return out


def split_point(text):
    """Where the prototype splits one paragraph: after the first ';' / ',' (+ optional 'and'), else before
    the first ' and '. Returns (first, second) or None."""
    m = re.match(r"^(.*?[;,])\s+(?:and\s+)?(.+)$", text, re.S | re.I) or re.match(r"^(.+?)\s+and\s+(.+)$", text, re.S | re.I)
    if not m:
        return None
    first = m.group(1).rstrip(";,").strip()
    second = m.group(2).strip()
    return (first if first.endswith(".") else first + "."), second[:1].upper() + second[1:]


def split_content(content):
    """Split a clause's content in two: at the second piece if it has several, else inside its single
    paragraph (split_point). Returns (first, second) or None when there is no sensible split."""
    if len(content) >= 2:
        return content[:1], content[1:]
    if len(content) == 1 and content[0]["type"] == "paragraph":
        parts = split_point(content[0]["text"])
        if parts:
            return ([{"type": "paragraph", "text": parts[0], "rich": parts[0]}],
                    [{"type": "paragraph", "text": parts[1], "rich": parts[1]}])
    return None


def split_heading(number, heading):
    """(number, heading) of the second half: '2.4' -> '2.4a'; a heading that starts with the number gets the
    new number, an unnumbered heading gets ' (continued)'."""
    if number:
        new = number + "a"
        if heading and NUMBER.match(heading):
            return new, new + heading[len(number):]
        return new, heading + " (continued)" if heading else new
    return None, (heading + " (continued)") if heading else None


def letters(n):
    """1 -> a, 26 -> z, 27 -> aa."""
    out = ""
    while n:
        n, r = divmod(n - 1, 26)
        out = chr(ord("a") + r) + out
    return out


AUTO_SUFFIX = re.compile(r"(\s*\((continued|part \d+)\))+$")


def part_names(rows):
    """Names for the parts of split clauses, as one series per original clause, in reading order:
    '1.2.1' -> '1.2.1a', '1.2.1b' ...; unnumbered 'Scope' -> 'Scope (part 2)', 'Scope (part 3)' ...
    rows: clause rows in seq order with clause_id, number, heading, split_from.
    Returns {clause_id: (number, heading)} for every part whose name changes. A heading the user edited
    (not the generated form) keeps its text; only its number is updated."""
    by_id = {r["clause_id"]: r for r in rows}

    def root(r):
        seen = set()
        while r.get("split_from") in by_id and r["clause_id"] not in seen:
            seen.add(r["clause_id"])
            r = by_id[r["split_from"]]
        return r

    series = {}
    for r in rows:                       # rows are in reading order, so parts come out in order
        if r.get("split_from"):
            series.setdefault(root(r)["clause_id"], []).append(r)

    names = {}
    for root_id, parts in series.items():
        base = by_id[root_id]
        base_number, base_heading = base["number"], base["heading"] or ""
        tail = base_heading[len(base_number):] if base_number and base_heading.startswith(base_number) else None
        for i, r in enumerate(parts, 1):
            heading = r["heading"] or ""
            generated = (r["number"] and heading.startswith(r["number"])) or AUTO_SUFFIX.search(heading) or not heading
            if base_number:
                number = base_number + letters(i)
                if not generated:
                    new_heading = heading
                elif tail is not None:
                    new_heading = number + tail
                else:
                    new_heading = f"{AUTO_SUFFIX.sub('', base_heading)} ({number})" if base_heading else number
            else:
                number = None
                new_heading = f"{AUTO_SUFFIX.sub('', base_heading)} (part {i + 1})" if generated else heading
            if (number, new_heading) != (r["number"], r["heading"]):
                names[r["clause_id"]] = (number, new_heading)
    return names

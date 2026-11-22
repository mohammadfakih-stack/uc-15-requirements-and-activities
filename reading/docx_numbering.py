"""Word automatic numbering -> the label Word shows ('1.2.1', 'a)', '•').

Word doesn't store list numbers in the text: a paragraph points at a list (numId + level), directly or
through its style, and Word counts. Without this, numbered headings and paragraphs of a Word file have no
numbers, so sub-clauses and items can't be recognised. The labels are put in front of the paragraph text
(docx_reader), so the rest of the pipeline sees the same text a PDF of the document would show.

Rules followed (ECMA-376 numbering):
- numPr on the paragraph wins over numPr on its style chain; numId 0 = numbering switched off.
- No ilvl given: the level whose <w:pStyle> is the paragraph's style, else level 0.
- Counters belong to the abstract list, so several numIds of one abstract list continue each other.
- A numId with <w:startOverride> restarts those levels the first time it is used.
- Counting a level restarts all deeper levels.
- lvlText '%1.%2' is filled from the counters; isLgl shows every level as a decimal; bullets -> '•'.
"""
from docx.oxml.ns import qn

ROMAN = [(1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"),
         (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]


def roman(n):
    out = ""
    for value, letters in ROMAN:
        while n >= value:
            out, n = out + letters, n - value
    return out


def letters(n):
    """1 -> a, 26 -> z, 27 -> aa (Word repeats the letter)."""
    return chr(ord("a") + (n - 1) % 26) * ((n - 1) // 26 + 1)


def format_number(n, fmt):
    if fmt == "lowerLetter":
        return letters(n)
    if fmt == "upperLetter":
        return letters(n).upper()
    if fmt == "lowerRoman":
        return roman(n)
    if fmt == "upperRoman":
        return roman(n).upper()
    if fmt == "decimalZero":
        return f"{n:02d}"
    return str(n)                       # decimal and anything exotic


def val(el, tag):
    child = el.find(qn(tag)) if el is not None else None
    return child.get(qn("w:val")) if child is not None else None


class Level:
    def __init__(self, lvl):
        self.start = int(val(lvl, "w:start") or 1)
        self.fmt = val(lvl, "w:numFmt") or "decimal"
        self.text = val(lvl, "w:lvlText")
        self.style = val(lvl, "w:pStyle")
        self.legal = lvl.find(qn("w:isLgl")) is not None


class Numbering:
    """Renders list labels in document order. Call label() for every paragraph, in reading order."""

    def __init__(self, doc):
        self.abstracts = {}       # abstractNumId -> {ilvl: Level}
        self.nums = {}            # numId -> (abstractNumId, {ilvl: start override})
        self.counters = {}        # abstractNumId -> {ilvl: current value}
        self.used = set()         # numIds seen (start overrides apply on first use)
        self.styles = {s.get(qn("w:styleId")): s for s in doc.styles.element.findall(qn("w:style"))}
        try:
            root = doc.part.numbering_part.element
        except (KeyError, NotImplementedError):
            return
        style_links = {}
        for an in root.findall(qn("w:abstractNum")):
            aid = an.get(qn("w:abstractNumId"))
            self.abstracts[aid] = {int(l.get(qn("w:ilvl"))): Level(l) for l in an.findall(qn("w:lvl"))}
            link = val(an, "w:numStyleLink")
            if link:
                style_links[aid] = link
        for num in root.findall(qn("w:num")):
            overrides = {}
            for o in num.findall(qn("w:lvlOverride")):
                start = val(o, "w:startOverride")
                if start is not None:
                    overrides[int(o.get(qn("w:ilvl")))] = int(start)
            self.nums[num.get(qn("w:numId"))] = (val(num, "w:abstractNumId"), overrides)
        # an abstract list that only links to a numbering style uses that style's list definition
        for aid, style_id in style_links.items():
            target = self.style_numpr(style_id)
            if target and target[0] in self.nums:
                self.abstracts[aid] = self.abstracts.get(self.nums[target[0]][0], {})

    def style_numpr(self, style_id):
        """(numId, ilvl or None) from a style or the styles it is based on."""
        seen = set()
        while style_id and style_id not in seen:
            seen.add(style_id)
            style = self.styles.get(style_id)
            if style is None:
                return None
            numpr = style.find(f"{qn('w:pPr')}/{qn('w:numPr')}")
            if numpr is not None and val(numpr, "w:numId") is not None:
                ilvl = val(numpr, "w:ilvl")
                return val(numpr, "w:numId"), int(ilvl) if ilvl is not None else None
            style_id = val(style, "w:basedOn")
        return None

    def resolve(self, p):
        """(numId, ilvl) the paragraph is numbered with, or None."""
        ppr = p.find(qn("w:pPr"))
        style_id = val(ppr, "w:pStyle")
        numpr = ppr.find(qn("w:numPr")) if ppr is not None else None
        num_id = val(numpr, "w:numId") if numpr is not None else None
        ilvl = val(numpr, "w:ilvl") if numpr is not None else None
        ilvl = int(ilvl) if ilvl is not None else None
        if num_id is None:
            from_style = self.style_numpr(style_id)
            if from_style is None:
                return None
            num_id = from_style[0]
            ilvl = ilvl if ilvl is not None else from_style[1]
        if num_id == "0" or num_id not in self.nums:
            return None
        abstract = self.abstracts.get(self.nums[num_id][0], {})
        if ilvl is None:      # level linked to the paragraph's style, else level 0
            ilvl = next((i for i, lvl in abstract.items() if style_id and lvl.style == style_id), 0)
        return num_id, ilvl

    def label(self, p):
        """Label Word shows in front of paragraph element `p` ('' when not numbered). Advances the count."""
        found = self.resolve(p)
        if found is None:
            return ""
        num_id, ilvl = found
        aid, overrides = self.nums[num_id]
        levels = self.abstracts.get(aid, {})
        level = levels.get(ilvl)
        if level is None:
            return ""
        counters = self.counters.setdefault(aid, {})
        if num_id not in self.used:
            self.used.add(num_id)
            for lv in overrides:
                counters.pop(lv, None)

        def start(i):
            return overrides.get(i, levels[i].start if i in levels else 1)

        counters[ilvl] = counters[ilvl] + 1 if ilvl in counters else start(ilvl)
        for deeper in [k for k in counters if k > ilvl]:
            del counters[deeper]

        if level.fmt == "bullet":
            return "•"
        if level.fmt == "none" or not level.text:
            return ""
        text = level.text
        for i in range(9, 0, -1):          # %10 doesn't exist; go high -> low so %1 doesn't eat %1x
            token = f"%{i}"
            if token in text:
                lv = levels.get(i - 1)
                n = counters.get(i - 1, start(i - 1))
                fmt = "decimal" if level.legal or lv is None else lv.fmt
                text = text.replace(token, format_number(n, fmt))
        return text.strip()

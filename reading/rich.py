MARK = {(True, False): "**", (False, True): "*", (True, True): "***"}


def styled(pieces):
    """[(text, bold, italic), ...] -> 'plain **bold** *italic* text'; neighbours with the same style merged."""
    out, buf = [], []
    cur = (False, False)

    def flush():
        if not buf:
            return
        text = "".join(buf)
        mark = MARK.get(cur)
        if mark and text.strip():
            lead = text[:len(text) - len(text.lstrip())]
            trail = text[len(text.rstrip()):]
            out.append(f"{lead}{mark}{text.strip()}{mark}{trail}")
        else:
            out.append(text)
        buf.clear()

    for text, bold, italic in pieces:
        style = (bool(bold), bool(italic)) if text.strip() else cur
        if style != cur:
            flush()
            cur = style
        buf.append(text)
    flush()
    return "".join(out)


def to_markdown(pieces):
    """[(text, bold, italic[, link]), ...] -> markdown with **bold**, *italic* and [text](link).
    Only real links from the document are used; spaces between two parts of one link stay inside it."""
    groups = []
    for piece in pieces:
        text, bold, italic = piece[:3]
        link = piece[3] if len(piece) > 3 else None
        if groups and (link == groups[-1][0] or not text.strip()):
            groups[-1][1].append((text, bold, italic))
        else:
            groups.append([link, [(text, bold, italic)]])

    out = []
    for link, group in groups:
        md = styled(group)
        if link and md.strip():
            lead = md[:len(md) - len(md.lstrip())]
            trail = md[len(md.rstrip()):]
            md = f"{lead}[{md.strip()}]({link}){trail}"
        out.append(md)
    return " ".join("".join(out).split())

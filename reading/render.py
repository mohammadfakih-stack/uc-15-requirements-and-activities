import re
from html import escape

SAFE_LINK = re.compile(r"^(https?:|mailto:|tel:|#)", re.I)


def inline(text):
    """Markdown bold/italic/links -> HTML. Text is escaped first; only http(s)/mailto/tel/# links
    become clickable (anything else, e.g. 'javascript:', stays plain text)."""
    html = escape(text)
    html = re.sub(r"\*\*\*(.+?)\*\*\*", r"<b><i>\1</i></b>", html)
    html = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html)
    html = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", html)
    html = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link_html, html)
    return html.replace("&lt;br&gt;", "<br>")


def link_html(m):
    """[text](target) -> <a>. '#page=N' (link to another page of the same PDF) -> anchor '#pageN'."""
    text, target = m.group(1), m.group(2)
    page = re.fullmatch(r"#page=(\d+)", target)
    if page:
        return f'<a href="#page{page.group(1)}">{text}</a>'
    if not SAFE_LINK.match(target):
        return text
    return f'<a href="{target}" target="_blank" rel="noopener">{text}</a>'


def is_table(text):
    return text.startswith("|") and "\n|---" in text


def table_rows(text):
    """Markdown table -> (header or None, rows). Cells keep their markdown (bold, links, <br>)."""
    lines = [re.split(r"(?<!\\)\|", line.strip())[1:-1] for line in text.splitlines()]
    clean = [[c.strip().replace("\\|", "|") for c in line] for line in lines]
    header, body = clean[0], clean[2:]
    return (header if any(header) else None), body


def table_html(text):
    header, rows = table_rows(text)
    html = '<table class="md">'
    if header:
        html += "<tr>" + "".join(f"<th>{inline(c)}</th>" for c in header) + "</tr>"
    for row in rows:
        html += "<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>"
    return html + "</table>"


def md(text):
    """Markdown paragraph or table -> HTML."""
    return table_html(text) if is_table(text) else inline(text)

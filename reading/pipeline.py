from reading.pdf_reader import read_pdf
from reading.docx_reader import read_docx
from reading.cleaning import clean
from reading.tables import mark_pdf_tables
from reading.headings import mark_bookmark_headings, mark_native_headings, mark_numbered_headings, mark_big_headings, mark_numbered_paragraphs, mark_part_headings, mark_appendix_headings, mark_image_numbered_paragraphs, mark_style_headings, mark_title_heading, normalize_levels
from reading.items import mark_items
from reading.tree import build_tree
from reading.validate import validate


def run(path):
    """All steps for one document, through the orchestrator (declared structure -> Docling -> our rules).
    Returns (blocks, toc, clauses, issues). Settings (environment):
      UC108_USE_DOCLING  1 (default) / 0      UC108_ORDER  docling_first (default) / rules_first (faster, but misses headings only Docling sees: bold letter or capitals headings)
      UC108_CONTENTS     ours (default) / tocpdf_first"""
    import os
    from reading.orchestrator import orchestrate
    blocks, toc, clauses, issues, report = orchestrate(
        path, order=os.environ.get("UC108_ORDER", "docling_first"),
        use_docling=os.environ.get("UC108_USE_DOCLING", "1") != "0",
        contents_reader=os.environ.get("UC108_CONTENTS", "ours"))
    run.last_report = report                               # which path was used, confidence, review flag
    return blocks, toc, clauses, issues


def run_rules(path):
    """The previous flow: our rules only (bookmarks and Word styles included). Returns (blocks, toc, clauses, issues)."""
    reader = read_docx if path.lower().endswith(".docx") else read_pdf
    blocks, toc = reader(path)
    clean(blocks, toc)
    mark_pdf_tables(blocks)
    mark_bookmark_headings(blocks, toc)
    mark_native_headings(blocks)
    mark_numbered_headings(blocks)
    mark_numbered_paragraphs(blocks)
    mark_part_headings(blocks)
    mark_appendix_headings(blocks)
    mark_big_headings(blocks)
    mark_image_numbered_paragraphs(blocks)
    mark_style_headings(blocks)
    mark_title_heading(blocks)
    normalize_levels(blocks)
    mark_items(blocks)
    clauses = build_tree(blocks)
    return blocks, toc, clauses, validate(blocks, clauses)

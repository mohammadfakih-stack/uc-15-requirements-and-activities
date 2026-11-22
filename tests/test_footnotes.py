"""OI-42: footnotes are kept, as a "Footnotes" section at the end, for HTML and files; dropped page parts are counted."""
from processor import outline as ol
from processor.sections import Outline, Section, with_footnotes

PAGE = """<main>
<nav>Home > Guidance</nav>
<h2>1. Purpose</h2><p>A FRMI should establish minimum down payments.<sup><a href="#fn1">Footnote 1</a></sup></p>
<h2>2. Scope</h2><p>A FRMI should verify income.</p>
<aside class="related">Related links: other guidelines</aside>
<aside class="wb-fnote" role="note"><h2>Footnotes</h2><dl>
 <dt>Footnote 1</dt><dd><p>The FRMI should separately outline the underwriting criteria.</p>
 <p class="fn-rtn"><a href="#fn1-rf">Return to footnote 1 referrer</a></p></dd>
 <dt>Footnote 2</dt><dd><p>Mortgage insurance also includes reinsurance.</p></dd></dl></aside>
</main>"""


def test_html_footnotes_become_the_last_section():
    o = ol.from_html("d", PAGE)
    assert [s.heading for s in o.sections] == ["1. Purpose", "2. Scope", "Footnotes"]
    notes = o.sections[-1]
    assert "The FRMI should separately outline the underwriting criteria." in notes.text
    assert "Mortgage insurance also includes reinsurance." in notes.text
    assert "Return to footnote" not in notes.text
    assert notes.level == o.sections[0].level and notes.trail == ["Footnotes"]
    assert o.footnotes == len(notes.text) and o.report()["footnotes"] == o.footnotes


def test_other_dropped_parts_are_counted_as_noise():
    o = ol.from_html("d", PAGE)
    assert o.noise == {"nav": len("Home > Guidance"), "aside": len("Related links: other guidelines")}
    assert all("Related links" not in s.text for s in o.sections)


def test_a_page_without_footnotes_is_unchanged():
    o = ol.from_html("d", "<h2>1. Purpose</h2><p>A bank shall act.</p>")
    assert [s.heading for s in o.sections] == ["1. Purpose"] and o.footnotes == 0


def test_a_files_footnote_blocks_are_kept_the_same_way():
    o = Outline("d", "reader:rules", [Section("Part 1", ["Part 1"], 1, ""),
                                      Section("1", ["Part 1", "1"], 2, "The bank shall report.")])
    with_footnotes(o, ["1 Amended 2023.", "  ", "2 See the Act."])
    assert o.sections[-1] == Section("Footnotes", ["Footnotes"], 1, "1 Amended 2023.\n\n2 See the Act.")
    assert o.footnotes == len("1 Amended 2023.\n\n2 See the Act.")


def test_a_docling_failure_is_reported_and_a_switched_off_docling_is_not():
    from processor.sections import docling_failure
    step = {"step": "docling", "matched": None, "entries": None, "accepted": False}
    assert docling_failure({"steps": [dict(step, why="Docling stopped (offline); our reader is used")]}) == \
        "Docling: Docling stopped (offline); our reader is used"
    assert docling_failure({"steps": [dict(step, why="switched off")]}) == ""
    assert docling_failure({"steps": [dict(step, matched=266, accepted=True, why="")]}) == ""


# ------------------------------------------------- CHG-025 hand check fixes (2026-11-18) --

def test_a_numbered_list_that_never_comes_back_is_not_a_contents_page():
    # OSFI: "Embedding files is only permitted within the following pages of the LIFE returns:" and its list
    items = "".join(f"<p>10.00{k} – Affidavit Verifying Annual Return form {k}</p>" for k in range(6))
    o = ol.from_html("d", "<h2>1. Filing</h2><p>Embedding files is only permitted within the following pages of the "
                          "LIFE returns:</p>" + items + "<h2>2. Totals</h2><p>All totals must be included.</p>")
    kept = " ".join(s.heading + " " + s.text for s in o.sections)
    assert all(f"Affidavit Verifying Annual Return form {k}" in kept for k in range(6)) and "toc" not in o.noise


def test_a_contents_list_whose_titles_come_back_is_removed():
    toc = "".join(f"<p>Chapter {k}: Topic number {k} – what it covers</p>" for k in range(1, 7))
    body = "".join(f"<h2>Chapter {k}: Topic number {k}</h2><p>The firm should do thing {k}.</p>" for k in range(1, 7))
    o = ol.from_html("d", "<p>The statement has the following chapters:</p>" + toc +
                     "<p>The proposals reflect the revised structure of the statement, as the chapters below set out.</p>" + body)
    assert o.noise.get("toc", 0) > 0
    assert not any("what it covers" in s.text for s in o.sections)


def test_a_long_paragraph_under_a_download_label_is_kept():
    intro = "The Capital Adequacy Requirements (CAR) for banks are set out in nine chapters. " * 6
    o = ol.from_html("d", f"<h2>PDF 714.67 KB</h2><p>Related document A</p><p>{intro}</p><h2>Chapter 2</h2><p>x.</p>")
    assert any("set out in nine chapters" in s.text for s in o.sections)
    assert o.noise["website"] == len("PDF 714.67 KB") + len("Related document A")


def test_a_header_inside_the_body_is_kept_and_the_banner_dropped():
    page = ('<header role="banner">Government of Canada Menu</header>'
            '<article><header><h3>Principle 4 – Disclosures should be consistent over time</h3></header>'
            '<p>Disclosures should be consistent.</p></article>')
    o = ol.from_html("d", page)
    assert [s.heading for s in o.sections] == ["Principle 4 – Disclosures should be consistent over time"]
    assert o.noise == {"header": len("Government of Canada Menu")}


def test_footnote_marks_on_a_contents_page_are_not_kept_as_footnotes():
    from reading.blocks import Block
    from processor.sections import _contents_entry
    toc = Block(text="8.1 - Risk assessment ........ 17", page=2, order=1, role="noise", noise_reason="toc")
    entry = Block(text="8.2 - Risk areas", page=2, order=2, role="noise", noise_reason="footnote")
    note = Block(text="2 Replaced by Law No. 36 of 2014.", page=5, order=3, role="noise", noise_reason="footnote")
    page_no = Block(text="15 / 2023 / 3331", page=6, order=4, role="noise", noise_reason="footnote")
    pages = {toc.page}
    assert [_contents_entry(b, pages) for b in (entry, note, page_no)] == [True, False, True]


def test_the_metadata_rule_keeps_wrapped_lines_and_margin_headings():
    from reading.blocks import Block
    from reading.cleaning import mark_metadata

    def marks(lines):
        blocks = [Block(text=t, page=1, order=i) for i, t in enumerate(lines)]
        mark_metadata(blocks)
        return [b.noise_reason for b in blocks]
    assert marks(["established in section 811 of the Antiterrorism and",
                  "Effective Death Penalty Act of 1996 (Public Law 104–132) to help"]) == [None, None]
    assert marks(["date.", "approved by the Attorney General, in consultation with the"]) == [None, None]
    assert marks(["within 10 days after it is made.", "Effective date of rule"]) == [None, None]
    assert marks(["Guideline title", "(Last Updated February 2026)", "Approved by: Board"]) == \
        [None, "metadata", "metadata"]

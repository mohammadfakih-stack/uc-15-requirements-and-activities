"""Finding a regulation's structure in HTML and plain text (processor/outline.py, CHG-022 / 025 stage C)."""
import pytest
from processor import outline as ol
from processor.sections import outline_for


def trails(o):
    return [" > ".join(s.trail) for s in o.sections if s.heading]


def test_html_heading_tags_give_the_trail():
    html = ("<h1>Guideline B-20</h1><h2>1. Purpose</h2><p>This guideline applies.</p>"
            "<h3>1.1 Scope</h3><p>Banks shall comply.</p><h2>2. Requirements</h2><p>A bank must.</p>")
    o = ol.from_html("g", html)
    assert trails(o) == ["Guideline B-20", "Guideline B-20 > 1. Purpose", "Guideline B-20 > 1. Purpose > 1.1 Scope",
                         "Guideline B-20 > 2. Requirements"]
    assert o.sections[2].text == "Banks shall comply."


def test_html_without_heading_tags_uses_the_lines():
    # EDB's content_html: no heading tags; paragraphs and bold carry the structure
    html = ("<p>PART I</p><p>Chapter 1</p><p>Article 1</p><p>A licensee shall keep records.</p>"
            "<p>Article 2</p><ul><li>(a) report;</li><li>(b) disclose.</li></ul><p>Chapter 2</p><p>Article 3</p>"
            "<p>Text.</p><p><strong>Hamad Bin Isa Al Khalifa</strong></p>")
    o = ol.from_html("law", html)
    assert "PART I > Chapter 1 > Article 2" in trails(o)
    assert "PART I > Chapter 2 > Article 3" in trails(o)
    assert not any("Hamad" in t for t in trails(o))         # a bold signature isn't a heading
    art2 = next(s for s in o.sections if s.heading == "Article 2")
    assert art2.text == "(a) report;\n(b) disclose."


def test_a_run_in_heading_after_a_reference_is_split():
    # OSFI: a sub-heading runs straight on after a footnote reference, in one long line
    body = "The method applies to banks. " * 20
    html = (f"<h3>9.5.2 Sensitivities-Based Method</h3><div>{body}[Basel Framework, MAR21.1]9.5.2.1 Main Concepts "
            f"The sensitivities are computed. {body}[Basel Framework, MAR21.2]9.5.2.2 Instruments Subject "
            f"Each instrument is covered. {body}</div>")
    o = ol.from_html("osfi", html)
    heads = [s.heading for s in o.sections if s.heading]
    assert heads[0] == "9.5.2 Sensitivities-Based Method"
    assert heads[1].startswith("9.5.2.1 Main Concepts") and heads[2].startswith("9.5.2.2 Instruments")


def test_flattened_text_is_split_at_provisions_not_cross_references():
    filler = "A reporting entity shall keep records of the transaction for five years. " * 8
    text = (f"Interpretation 1 (1) In these Regulations, terms have the meaning in subsection 248(1) of the Income "
            f"Tax Act. {filler} Records 2 (1) A financial entity shall keep a record. {filler} "
            f"SOR/2019-240, s. 23 6 (1) A financial services cooperative shall verify. {filler}")
    o = ol.from_text("reg", text)
    assert [s.heading for s in o.sections if s.heading] == ["1", "2", "6"]   # 248(1) is a cross-reference


def test_a_sentence_starting_with_a_weak_keyword_is_not_a_heading():
    filler = "The record must be kept. " * 10
    o = ol.from_text("reg", f"Subsection (2) does not apply if a securities dealer is required to keep it. {filler}")
    assert not any(s.heading for s in o.sections)


def test_a_contents_page_is_left_out():
    toc = "\n".join(f"Article {i} Title {i} ........ {i + 2}" for i in range(1, 8))
    body = "\n".join(f"Article {i}\nThe bank shall do thing {i}." for i in range(1, 8))
    o = ol.from_text("law", toc + "\n" + body)
    assert o.noise.get("toc", 0) > 0
    assert [s.heading for s in o.sections if s.heading] == [f"Article {i}" for i in range(1, 8)]


def test_website_sections_are_left_out_and_counted():
    html = ("<h1>Guideline</h1><h2>Related links</h2><ul><li>Another page</li></ul>"
            "<h2>1. Purpose</h2><p>Banks shall comply.</p><h2>PDF 1.86 MB</h2>")
    o = ol.from_html("g", html)
    assert "Related links" not in [s.heading for s in o.sections]
    assert o.noise["website"] > 0 and "Another page" not in "".join(s.text for s in o.sections)


def test_arabic_articles_with_ordinal_words_and_arabic_digits():
    text = "الفصل الأول\nأحكام عامة\nالمادة الأولى\nيجب على البنك.\nالمادة الثانية\nيلتزم البنك.\nالمادة ٣\nنص."
    o = ol.from_text("ar", text)
    heads = [s.heading for s in o.sections if s.heading]
    assert heads[:2] == ["الفصل الأول", "المادة الأولى"] and "المادة ٣" in heads


def test_outline_for_falls_back_to_html_then_text(tmp_path):
    fake = tmp_path / "act.pdf"
    fake.write_bytes(b"<html>not a pdf</html>")
    doc = {"source_document": "a", "text": "Article 1\nA bank shall.", "file": str(fake), "file_type": "pdf"}
    o = outline_for(doc, settings={"enabled": True, "docling": False, "ocr": False, "keep_language": "en",
                                   "cache_dir": str(tmp_path / "cache")})
    assert o.source == "text" and "not a PDF" in o.fallback
    doc = {"source_document": "b", "text": "flat", "html": "<h2>Article 1</h2><p>A bank shall.</p>", "file": None}
    assert outline_for(doc).source == "html"


def test_item_levels_follow_the_indent_when_a_shallower_style_comes_later():
    # Alberta f13 section 10: (a)..(j) items, then the subsections (2), (3) further left (reader fix 7)
    from reading.blocks import Block
    from reading.items import mark_items
    lines = [("10 Duty to provide information", 150, "heading"), ("(a) the supplier's name,", 208.9, None),
             ("(j) that the consumer has the right,", 208.9, None), ("(2) If the consumer requests it", 198.7, None),
             ("must be provided within a reasonable time.", 198.7, None), ("(3) The information must be given", 198.7, None),
             ("(a) by the agent, or", 207.2, None), ("(b) by the supplier.", 206.7, None)]
    blocks = [Block(text=t, page=9, order=i, x0=x, role=r) for i, (t, x, r) in enumerate(lines)]
    mark_items(blocks)
    assert [(b.item_label, b.item_level) for b in blocks if b.role == "item"] == \
        [("a", 1), ("j", 1), ("2", 1), ("3", 1), ("a", 2), ("b", 2)]


def test_item_levels_without_positions_keep_the_order_rule():
    from reading.blocks import Block
    from reading.items import mark_items
    blocks = [Block(text=t, page=None, order=i) for i, t in enumerate(["(a) first", "(i) inner", "(2) later"])]
    mark_items(blocks)
    assert [b.item_level for b in blocks] == [1, 2, 3]


def test_item_positions_are_compared_on_the_same_page_only():
    # US Public Law 107-56: a left page's margin is 131, the right page's 203; '(1)' at 151 sits under '(b)' at 131
    from reading.blocks import Block
    from reading.items import mark_items
    lines = [("(a) FINDINGS.—Congress finds that—", 203, 1), ("(6) Many Arab Americans have", 223, 1),
             ("(b) SENSE OF CONGRESS.—It is the sense of Congress that—", 131, 2),
             ("(1) the civil rights of all Americans,", 151, 2), ("(2) any acts of violence", 151, 2)]
    blocks = [Block(text=t, page=p, order=i, x0=x) for i, (t, x, p) in enumerate(lines)]
    mark_items(blocks)
    assert [(b.item_label, b.item_level) for b in blocks] == [("a", 1), ("6", 2), ("b", 1), ("1", 2), ("2", 2)]


def test_right_to_left_items_keep_the_order_rule():
    # an Arabic line's left edge follows its length, not its indent
    from reading.blocks import Block
    from reading.items import mark_items
    lines = [("أ) البند الأول من القائمة الطويلة", 300), ("١) الفقرة الفرعية", 420), ("ب) البند الثاني", 380)]
    blocks = [Block(text=t, page=1, order=i, x0=x) for i, (t, x) in enumerate(lines)]
    mark_items(blocks)
    assert [b.item_level for b in blocks] == [1, 2, 1]


# ------------------------------------------------- CHG-024: text without line breaks (2026-11-18) --

def test_a_contents_list_guides_the_split_of_flattened_text():
    body = " ".join(f"The public authority must consider point {k} before it answers the request." for k in range(30))
    text = ("About this guidance In detail What does FOIA say? How do we apply the exemption? What about the public "
            "interest test? " + "What does FOIA say? " + body + " How do we apply the exemption? " + body +
            " What about the public interest test? " + body)
    o = ol.from_text("ico", text, "ico")
    assert [s.heading for s in o.sections if s.heading] == \
        ["What does FOIA say?", "How do we apply the exemption?", "What about the public interest test?"]


def test_without_a_contents_list_nothing_is_cut_by_titles():
    text = " ".join(f"The firm should review its records for item {k} every month." for k in range(80))
    assert [s.heading for s in ol.from_text("d", text, "d").sections] == [""]


def test_a_table_is_not_taken_for_a_contents_list():
    rows = " ".join(f"Field {k} ✓mandatory pic(X) - Right-padded with spaces {k} {k + 7}" for k in range(12))
    assert [s.heading for s in ol.from_text("d", "Table of contents " + rows + " " + rows, "osfi").sections] == [""]


def test_numbered_headings_straight_after_a_title_are_found():
    fca = ("MIFIDPRU 4.1 Application MIFIDPRU 4.1.1 This chapter applies to: (1) a firm; and (2) a parent. MIFIDPRU "
           "4.1.2 A firm must comply with the rules in this chapter at all times and keep records of how it does so. ")
    assert [s.heading for s in ol.from_text("d", fca * 2, "fca").sections][:3] == \
        ["MIFIDPRU 4.1 Application", "MIFIDPRU 4.1.1", "MIFIDPRU 4.1.2"]
    pra = ("Section 3 Standardised Approach for Counterparty Credit Risk Article 274 Exposure Value 1. An institution "
           "may calculate a single exposure value at netting set level where the conditions in Article 275 are met. "
           "Calculation of the Replacement Cost Article 275 Replacement cost 1. The replacement cost shall be "
           "calculated in accordance with this Article and kept up to date by the institution at all times. ")
    assert [s.heading for s in ol.from_text("d", pra, "pra").sections][1:] == ["Article 274", "Article 275"]


@pytest.mark.parametrize("sentence", [
    "Firms should consult the PRA in advance, consistent with Fundamental Rule 7 (which requires openness).",
    "Where section 394 is applicable, the DMC will be required to disclose the material relied upon.",
    "14.8 An Article 109 undertaking must allocate the total amount of financial resources and own funds.",
    "See The Green Book (2022) guidance for the discount rate used in the cost benefit analysis.",
    "Two respondents commented on equivalence with EU’s Solvency II 3.26 Two respondents commented on it.",
])
def test_a_reference_inside_a_sentence_is_not_cut(sentence):
    assert [s.heading for s in ol.from_text("d", (sentence + " ") * 8, "pra").sections] == [""]

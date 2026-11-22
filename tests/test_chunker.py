"""Packing sections into page-sized chunks with their context (processor/chunker.py, CHG-023 stage D)."""
from processor.chunker import pack
from processor.sections import Outline, Section


def outline(*sections):
    return Outline("doc", "text", list(sections))


def sec(heading, trail, level, text):
    return Section(heading, trail, level, text)


def test_small_sections_share_a_chunk_and_no_five_section_cap():
    secs = [sec(f"Article {i}", ["Part 1", f"Article {i}"], 2, "A bank shall comply.") for i in range(1, 9)]
    chunks = pack(outline(sec("Part 1", ["Part 1"], 1, ""), *secs))
    assert len(chunks) == 1                                       # 8 short articles: one chunk, no 5-section cap
    # each section starts a new paragraph (a blank line, which ends a sentence for requirement IDs)
    assert chunks[0].text.startswith("Part 1\n\nArticle 1\nA bank shall comply.\n\nArticle 2")


def test_a_chunk_closes_at_a_new_part_once_half_full():
    body = "A licensee shall keep records of every transaction. " * 40          # ~2,100 characters
    o = outline(sec("Part 1", ["Part 1"], 1, ""), sec("Article 1", ["Part 1", "Article 1"], 2, body),
                sec("Part 2", ["Part 2"], 1, ""), sec("Article 2", ["Part 2", "Article 2"], 2, "Short."))
    chunks = pack(o)
    assert [c.text.split("\n")[0] for c in chunks] == ["Part 1", "Part 2"]
    assert chunks[1].context == ""                                 # nothing above Part 2


def test_context_is_the_trail_above_the_first_section():
    body = "The bank shall verify identity. " * 100                              # ~3,200 characters
    o = outline(sec("Article 4", ["Part 2", "Chapter 3", "Article 4"], 3, body),
                sec("Article 5", ["Part 2", "Chapter 3", "Article 5"], 3, body))
    chunks = pack(o)
    assert chunks[1].text.startswith("Article 5") and chunks[1].context == "Part 2 > Chapter 3"


def test_a_long_section_is_cut_between_lines_with_its_lead_in_as_context():
    items = "\n".join(f"({chr(97 + i % 26)}) the customer's record number {i} shall be kept for five years;"
                      for i in range(80))
    s = sec("Article 17", ["Part 2", "Article 17"], 2, "The bank shall obtain the following:\n" + items)
    chunks = pack(outline(s))
    assert len(chunks) >= 2 and all(len(c.text) <= 3500 for c in chunks)
    assert chunks[1].context.startswith("Part 2\n(continued) Article 17")
    assert "Lead-in: The bank shall obtain the following:" in chunks[1].context
    joined = "\n".join(c.text for c in chunks)
    assert all(l in joined.split("\n") for l in s.text.split("\n"))   # every line kept whole, none lost


def test_a_very_long_line_is_cut_between_sentences_never_inside_one():
    line = " ".join(f"Sentence number {i} says the bank shall act." for i in range(200))
    chunks = pack(outline(sec("1", ["1"], 1, line)))
    assert len(chunks) > 1
    for c in chunks:
        for part in c.text.split("\n")[1:]:
            assert part.endswith(".")                              # each piece ends at a sentence end


def test_a_split_table_carries_its_header_row():
    rows = "\n".join(f"| code {i} | the bank shall report value {i} accurately |" for i in range(120))
    s = sec("Schedule 1", ["Schedule 1"], 1, "| Code | Meaning |\n|---|---|\n" + rows)
    chunks = pack(outline(s))
    assert len(chunks) > 1 and "Table columns: | Code | Meaning |" in chunks[1].context


def test_headings_offsets_point_into_the_text():
    o = outline(sec("Article 1", ["Article 1"], 1, "A."), sec("Article 2", ["Article 2"], 1, "B."))
    c = pack(o)[0]
    assert [c.text[at:at + 9] for at, _ in c.headings] == ["Article 1", "Article 2"]

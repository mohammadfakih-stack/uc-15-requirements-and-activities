"""CHG-011: source text cleaned before analysis, the same for every input (processor/cleaning.py)."""
import pytest

from processor import cleaning
from processor.sections import Outline, Section

ENGLISH = "Article 1. The bank shall keep records (see Schedule 2) for five years; fees: 10%."
ARABIC = "المادة 1: يجب على البنك الاحتفاظ بالسجلات لمدة خمس سنوات."


@pytest.mark.parametrize("text", [ENGLISH, ARABIC, "Persian: می‌خواهم", "Emoji join: 👩‍💻", ""])
def test_clean_text_is_unchanged(text):
    out, counts = cleaning.clean(text)
    assert out == text and counts == {}                                  # ZWNJ and ZWJ kept


@pytest.mark.parametrize("char,kind", [
    ("​", "zero_width"), ("⁠", "zero_width"), ("﻿", "zero_width"),
    ("­", "soft_hyphen"), ("‏", "direction_mark"), ("‎", "direction_mark"),
    ("‮", "direction_override"), ("⁦", "direction_override"), ("\U000E0041", "tag"),
])
def test_each_invisible_character_is_removed_and_counted(char, kind):
    out, counts = cleaning.clean(f"The bank{char} shall report.")
    assert out == "The bank shall report." and counts == {kind: 1}


def test_nfkc_folds_presentation_forms_and_full_width():
    out, _ = cleaning.clean("Ａｒｔｉｃｌｅ １ ﬁnes ﻻ")
    assert out == "Article 1 fines لا"


def test_damaged_arabic_is_repaired_and_counted():
    out, counts = cleaning.clean("يجب وضلللللع األموال في حساب.")
    assert "وضع" in out and "الأموال" in out and "ل" * 3 not in out
    assert counts.get("arabic_words_repaired", 0) >= 2


def test_flattened_arabic_is_repaired_without_losing_text():
    text = " ".join(["يجب وضلللللع األموال في حساب."] * 50)              # no line breaks at all
    out, counts = cleaning.clean(text)
    assert out.count("الأموال") == 50 and counts["arabic_words_repaired"] >= 100
    assert len(out.split()) == len(text.split())


def test_repair_can_be_switched_off():
    text = "يجب وضلللللع األموال."
    assert cleaning.clean(text, repair_arabic=False)[0] == text


def test_an_outline_is_cleaned_in_place_and_counted_once():
    o = Outline("doc", "text", [
        Section("Part​ 1", ["Part​ 1"], 1, ""),
        Section("Article 1", ["Part​ 1", "Article 1"], 2, "The bank‮ shall­ report."),
    ])
    cleaning.clean_outline(o)
    assert [s.heading for s in o.sections] == ["Part 1", "Article 1"]
    assert o.sections[1].trail == ["Part 1", "Article 1"]
    assert o.sections[1].text == "The bank shall report."
    assert o.cleaning == {"zero_width": 1, "direction_override": 1, "soft_hyphen": 1}
    assert o.report()["cleaning"] == o.cleaning
    assert cleaning.hidden(o.cleaning) == 1


def test_only_overrides_and_tags_count_as_hidden():
    assert cleaning.hidden({"zero_width": 5, "soft_hyphen": 2, "direction_mark": 3}) == 0
    assert cleaning.hidden({"tag": 4, "direction_override": 1}) == 5


# ------------------------------------------- stretch damage the reader leaves (OI-34) --

def _arabic_outline(text):
    return Outline("doc", "text", [Section("المادة 1", ["المادة 1"], 1, text)])


def test_a_damaged_document_gets_its_stray_lam_and_lost_alef_back():
    o = _arabic_outline("يجب على الجهة تحديد هوية كل شلخص وتسجيل رقام الحسابات.")
    cleaning.clean_outline(o, damaged_source=True)
    assert o.sections[0].text == "يجب على الجهة تحديد هوية كل شخص وتسجيل أرقام الحسابات."
    assert o.cleaning["arabic_words_restored"] == 2


def test_a_clean_document_is_left_alone():
    # measured: on clean Arabic the same rules turn real words the list doesn't know into others ('يجلب' -> 'يجب')
    text = "يجلب الجليد خلاص كل شلخص."
    o = _arabic_outline(text)
    cleaning.clean_outline(o)
    assert o.sections[0].text == text and "arabic_words_restored" not in o.cleaning


def test_a_damaged_document_gets_its_misplaced_full_stop_moved():
    o = _arabic_outline("يتعين على الدول الالتزام .بها و قد استلزم ذلك")
    cleaning.clean_outline(o, damaged_source=True)
    assert o.sections[0].text == "يتعين على الدول الالتزام بها. و قد استلزم ذلك"
    assert o.cleaning["full_stops_moved"] == 1


@pytest.mark.parametrize("text", [
    "أ. إنشاء علاقة عمل ب .إجراء عملية تحويل",       # the stop belongs to the list marker
    "المؤسسات المالية 1. .البنوك العاملة",              # after another stop
    "قانوني .ا الوحدة",                                 # a one-letter fragment
    "Section 2 .5 applies",                             # not Arabic
])
def test_full_stops_that_are_not_misplaced_stay(text):
    assert cleaning.move_leading_stops(text) == (text, 0)


def test_a_clean_document_keeps_its_full_stops():
    text = "قال الشاهد .وقد كان هناك"                       # clean text's few cases are typos: left alone
    o = _arabic_outline(text)
    cleaning.clean_outline(o)
    assert o.sections[0].text == text


def test_only_text_with_the_pdf_damage_signature_counts_as_damaged():
    assert not cleaning.source_is_damaged("يجب على البنك إبلاغ الهيئة. " * 50)
    assert cleaning.source_is_damaged("وضلللللع األموال " * 20)

"""CHG-017: a requirement's ID is built from the regulation's own sentence, so
re-wording by another model keeps it. Fakes only: no model, no database."""
import json
import os

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

from storage.requirement_activity_sync import (
    legacy_requirement_ref_key, requirement_ref_key, sync_requirements_and_activities)
from processor.requirement_analyzer import (RequirementAnalyzer, _anchor_quotes, _number_occurrences,
                                            _quote_sentence)
import processor.requirement_analyzer as ra_mod
from tests.test_held_back import OK, _acts
from tests.test_requirement_activity_spans import FakeRepo, REGULATION_ID

SOURCE = ("Article 1. The bank shall report every account to the authority within 30 days\n"
          "of opening it. The bank shall keep records for ten years.\n\n"
          "Article 2. The Central Bank may change the fee.")


def test_a_partial_quote_anchors_to_its_whole_sentence():
    whole = _quote_sentence("The bank shall report every account to the authority within 30 days "
                            "of opening it.", SOURCE)
    assert whole == _quote_sentence("report every account to the authority", SOURCE)
    assert whole == "the bank shall report every account to the authority within 30 days of opening it."


def test_a_quote_across_two_sentences_takes_both():
    s = _quote_sentence("opening it. The bank shall keep", SOURCE)
    assert s.startswith("the bank shall report") and s.endswith("for ten years.")


def test_a_quote_not_in_the_source_is_not_verified():
    assert _quote_sentence("The bank must report all accounts.", SOURCE) is None
    assert _quote_sentence("", SOURCE) is None


def test_arabic_forms_diacritics_and_invisible_marks_still_match():
    presentation = "ﺍﻟﺒﻨﻚ"            # البنك as PDF presentation forms
    source = f"يجب على {presentation} أن يبلغ‏ الهيئة."
    assert _quote_sentence("يجب على البَنْك أن يبلغ الهيئة", source) is not None


# Lists as in the Banking Control Law (Articles 9 and 12), where models quote a
# lead-in joined to an item (e2e 2026-11-06).
LIST = ("2) Granting a loan or issuing a guarantee in respect of: a. Member of its Board. "
        "b. Establishments in which a director has an interest. c. Persons who are guarantors.\n\n"
        "No person in the following cases shall be a director without approval of SAMA: "
        "a. If he held a post in a bank that was wound up. Such approval shall not be given "
        "lightly. b. If he was removed from a post in any bank.")


def _anchored(quote, source=LIST):
    r = {"requirement_local_id": "R0001", "q": quote, "chunk_id": 0}
    _anchor_quotes([r], {0: source})
    return r


def test_a_lead_in_joined_to_one_item_gets_the_items_own_id():
    joined = _anchored("Granting a loan or issuing a guarantee in respect of: "
                       "b. Establishments in which a director has an interest.")
    alone = _anchored("b. Establishments in which a director has an interest.")
    assert joined["quote_verified"] and joined["id_sentence"] == alone["id_sentence"]
    assert joined["quote"] == "b. Establishments in which a director has an interest."


def test_a_lead_in_with_two_items_and_a_skipped_sentence_is_found():
    r = _anchored("No person in the following cases shall be a director without approval of SAMA: "
                  "a. If he held a post in a bank that was wound up. "
                  "b. If he was removed from a post in any bank.")
    assert r["quote_verified"]
    assert r["quote"] == ("a. If he held a post in a bank that was wound up. … "
                          "b. If he was removed from a post in any bank.")
    assert "such approval" not in r["id_sentence"]


def test_list_pieces_out_of_order_are_not_verified():
    r = _anchored("Granting a loan or issuing a guarantee in respect of: "
                  "c. Persons who are guarantors. b. Establishments in which a director has an interest.")
    assert not r["quote_verified"] and "id_sentence" not in r


def test_list_pieces_from_different_sections_are_not_verified():
    lead, item = LIST.split("\n\n")
    r = {"requirement_local_id": "R0001", "chunk_id": 0,
         "q": "Granting a loan or issuing a guarantee in respect of: b. If he was removed from a post in any bank."}
    _anchor_quotes([r], {0: lead, 1: item})
    assert not r["quote_verified"]


def test_a_lead_in_with_an_invented_item_is_not_verified():
    r = _anchored("Granting a loan or issuing a guarantee in respect of: b. Companies owned by the state.")
    assert not r["quote_verified"]


def test_an_invented_lead_in_with_a_real_item_is_not_verified():
    r = _anchored("The bank shall never lend in respect of: "
                  "b. Establishments in which a director has an interest.")
    assert not r["quote_verified"]


def test_an_items_id_is_the_same_with_or_without_its_marker():
    # "a." follows a colon, "b." follows a full stop: both used to end the sentence before.
    for marked, bare in (("a. If he held a post in a bank that was wound up.",
                          "If he held a post in a bank that was wound up."),
                         ("b. If he was removed from a post in any bank.",
                          "If he was removed from a post in any bank.")):
        with_marker, without = _anchored(marked), _anchored(bare)
        assert with_marker["quote_verified"] and without["quote_verified"]
        assert with_marker["id_sentence"] == without["id_sentence"]
        assert with_marker["id_sentence"].startswith(marked[:2].lower())


def test_a_lead_ins_id_does_not_take_the_first_items_marker():
    r = _anchored("No person in the following cases shall be a director without approval of SAMA:")
    assert r["id_sentence"].endswith("approval of sama:")


ARABIC_LIST = "يلتزم البنك بما يلي: أ. إبلاغ الهيئة خلال ثلاثين يوما. ب. حفظ السجلات عشر سنوات."


def test_arabic_letter_markers_work_like_latin_ones():
    marked = _anchored("ب. حفظ السجلات عشر سنوات.", ARABIC_LIST)
    bare = _anchored("حفظ السجلات عشر سنوات.", ARABIC_LIST)
    joined = _anchored("يلتزم البنك بما يلي: ب. حفظ السجلات عشر سنوات.", ARABIC_LIST)
    assert marked["quote_verified"] and bare["quote_verified"] and joined["quote_verified"]
    assert marked["id_sentence"] == bare["id_sentence"] == joined["id_sentence"]


HYPHEN_LISTS = [   # (source, the third item's marker)
    ("يلتزم البنك بما يلي: 1 - إبلاغ الهيئة خلال ثلاثين يوما. 2 - حفظ السجلات عشر سنوات. 3 - تعيين مسؤول للالتزام.", "3 -"),
    ("يلتزم البنك بما يلي: ١- إبلاغ الهيئة خلال ثلاثين يوما. ٢- حفظ السجلات عشر سنوات. ٣- تعيين مسؤول للالتزام.", "٣-"),
    ("يلتزم البنك بما يلي: أ- إبلاغ الهيئة خلال ثلاثين يوما. ب- حفظ السجلات عشر سنوات. ج- تعيين مسؤول للالتزام.", "ج-"),
]


@pytest.mark.parametrize("source,marker", HYPHEN_LISTS)
def test_a_lead_in_joined_to_a_later_hyphen_item_is_verified(source, marker):
    # OI-09: the hyphen style ("1 -", "٢-", "أ-") is the common one in Arabic PDFs; a quote that skipped to a later
    # item verified 0 of 84 times on real text before.
    joined = _anchored(f"يلتزم البنك بما يلي: {marker} تعيين مسؤول للالتزام.", source)
    bare = _anchored("تعيين مسؤول للالتزام.", source)
    assert joined["quote_verified"] and bare["quote_verified"]
    assert joined["id_sentence"] == bare["id_sentence"]
    assert joined["quote"].startswith(marker)            # the item's own text, without the lead-in


@pytest.mark.parametrize("source,marker", HYPHEN_LISTS)
def test_a_hyphen_items_id_is_the_same_with_or_without_its_marker(source, marker):
    marked = _anchored(f"{marker} تعيين مسؤول للالتزام.", source)
    bare = _anchored("تعيين مسؤول للالتزام.", source)
    assert marked["quote_verified"] and bare["quote_verified"]
    assert marked["id_sentence"] == bare["id_sentence"]


def test_a_latin_word_before_a_dash_is_not_a_list_marker():
    # The wider rule read "; and - staff training" (BoE) as an item marked "and".
    text = "The firm must record the governance required to approve the changes; and - staff training."
    assert ra_mod._LIST_ITEM_START.split(text) == [text]
    assert _anchored("The firm must record the governance required to approve the changes; and - staff training.",
                     text)["id_sentence"] == ra_mod._match_form(text)


def _raw(*items):
    return [{"requirement_local_id": f"R{i:04d}", "q": q, "chunk_id": c, "source_document": d}
            for i, (q, c, d) in enumerate(items, start=1)]


def test_requirements_from_one_sentence_are_numbered_in_order():
    rows = _raw(("The bank shall keep records", 0, "main_body"),
                ("for ten years", 0, "main_body"),
                ("The bank shall keep records", 1, "attachment.pdf"),
                ("not in the text", 0, "main_body"))
    _anchor_quotes(rows, {0: SOURCE, 1: SOURCE})
    _number_occurrences(list(reversed(rows)))          # numbered in document order, whatever the list order
    assert [r.get("id_occurrence") for r in rows] == [1, 2, 1, None]
    assert [r["quote_verified"] for r in rows] == [True, True, True, False]


def test_a_removed_duplicate_does_not_shift_its_siblings_number():
    # Seen in the end-to-end test: the duplicate check merged away R0001, and the
    # remaining requirement from the same sentence was numbered 2 instead of 1.
    rows = _raw(("The bank shall keep records", 0, "main_body"),
                ("The bank shall keep records for ten years", 0, "main_body"))
    _anchor_quotes(rows, {0: SOURCE})
    survivor = rows[1:]
    _number_occurrences(survivor)
    assert survivor[0]["id_occurrence"] == 1


def _row(local_id, description, quote, source_reference="Article 1"):
    r = {"requirement_local_id": local_id, "description": description, "title": description[:20],
         "source_reference": source_reference, "source_document": "main_body", "q": quote,
         "chunk_id": 0, "source_refs": [], "requirement_type": "Policy and Procedure"}
    _anchor_quotes([r], {0: SOURCE})
    _number_occurrences([r])
    return r


def test_the_id_ignores_the_models_wording_and_citation_style():
    a = _row("R1", "Report each account within 30 days.", "report every account", "Article 1")
    b = _row("R1", "Accounts must be reported to the authority.", "The bank shall report every "
             "account to the authority within 30 days of opening it.", "Article (1)")
    assert requirement_ref_key(REGULATION_ID, a) == requirement_ref_key(REGULATION_ID, b)


def test_without_a_found_quote_the_legacy_id_is_used():
    r = _row("R1", "Some wording.", "not in the text")
    assert requirement_ref_key(REGULATION_ID, r) == legacy_requirement_ref_key(
        REGULATION_ID, "Article 1", "Some wording.")


def test_a_model_switch_changes_nothing_stored():
    repo = FakeRepo()
    first = [_row("R1", "Report each account within 30 days.", "report every account"),
             _row("R2", "Keep records ten years.", "keep records for ten years")]
    sync_requirements_and_activities(repo, REGULATION_ID, "V1", first, _acts(R1=OK, R2=OK))
    other_model = [_row("R1", "The bank reports accounts to the authority.",
                        "The bank shall report every account"),
                   _row("R2", "Records are retained for a decade.",
                        "The bank shall keep records for ten years.")]
    out = sync_requirements_and_activities(repo, REGULATION_ID, "V2", other_model,
                                           _acts(R1=OK, R2=OK))
    assert out["requirements_unchanged"] == 2
    assert out["requirements_inserted"] == 0 and out["requirements_superseded"] == 0


# -------------------------------------------------- converting stored IDs --

R1 = ("Report each account within 30 days.", "report every account")
R2 = ("Keep records ten years.", "keep records for ten years")


def _legacy_store(repo, version="V1", rows=(R1, R2)):
    """Rows saved before CHG-017: no quote, so they get legacy keys."""
    old = [_row(f"R{i}", d, "") for i, (d, _) in enumerate(rows, start=1)]
    sync_requirements_and_activities(repo, REGULATION_ID, version, old,
                                     _acts(**{r["requirement_local_id"]: OK for r in old}))
    return {r["ref_key"]: rid for rid, r in repo.requirements.items()}


def test_stored_rows_take_the_new_id_and_keep_their_history():
    repo = FakeRepo()
    before = _legacy_store(repo)
    rows = [_row("R1", *R1), _row("R2", *R2)]
    out = sync_requirements_and_activities(repo, REGULATION_ID, "V2", rows, _acts(R1=OK, R2=OK))
    assert out["requirements_rekeyed"] == 2 and out["requirements_unchanged"] == 2
    assert out["requirements_inserted"] == 0 and out["requirements_superseded"] == 0
    assert sorted(before.values()) == sorted(repo.requirements)          # same rows, same ids
    assert {r["ref_key"] for r in repo.requirements.values()} == {
        requirement_ref_key(REGULATION_ID, r) for r in rows}
    assert all(repo.spans_for(rid) == [("V1", None)] for rid in repo.requirements)


def test_after_conversion_a_model_switch_changes_nothing():
    repo = FakeRepo()
    _legacy_store(repo)
    sync_requirements_and_activities(repo, REGULATION_ID, "V2", [_row("R1", *R1), _row("R2", *R2)],
                                     _acts(R1=OK, R2=OK))
    reworded = [_row("R1", "Accounts go to the authority.", "The bank shall report every account"),
                _row("R2", "Retain records a decade.", "The bank shall keep records")]
    out = sync_requirements_and_activities(repo, REGULATION_ID, "V3", reworded, _acts(R1=OK, R2=OK))
    assert out["requirements_unchanged"] == 2 and out["requirements_rekeyed"] == 0
    assert out["requirements_inserted"] == 0 and out["requirements_superseded"] == 0


def test_a_requirement_reworded_during_conversion_churns_once():
    repo = FakeRepo()
    _legacy_store(repo)
    rows = [_row("R1", *R1), _row("R2", "Different wording this time.", R2[1])]
    out = sync_requirements_and_activities(repo, REGULATION_ID, "V2", rows, _acts(R1=OK, R2=OK))
    assert out["requirements_rekeyed"] == 1
    assert out["requirements_inserted"] == 1 and out["requirements_superseded"] == 1


def test_a_retired_stored_row_is_converted_and_brought_back():
    repo = FakeRepo()
    _legacy_store(repo)
    _legacy_store(repo, "V2", rows=(R1,))                                   # R2 retired in V2
    rows = [_row("R1", *R1), _row("R2", *R2)]
    out = sync_requirements_and_activities(repo, REGULATION_ID, "V3", rows, _acts(R1=OK, R2=OK))
    assert out["requirements_rekeyed"] == 2 and out["requirements_reactivated"] == 1
    assert out["requirements_inserted"] == 0 and len(repo.requirements) == 2


def test_the_analyzer_returns_quotes_and_ids(monkeypatch):
    ra = RequirementAnalyzer()
    extracted = {"r": [
        {"t": "Report accounts in 30 days.", "s": "Article 1", "a": "the bank", "n": "mandatory",
         "c": "", "x": [], "p": "Reporting", "q": "report every account to the authority"},
        {"t": "Keep records.", "s": "Article 1", "a": "the bank", "n": "mandatory",
         "c": "", "x": [], "p": "Records", "q": "an invented sentence"}]}

    def complete(step, prompt, **kw):
        if step == "req-extract":
            return json.dumps(extracted)
        if step == "req-classify":
            return json.dumps({"r": [{"i": i, "y": "Principle", "h": "h", "d": "OBL", "w": ""}
                                     for i in ("R0001", "R0002")]})
        return json.dumps({"d": []})
    ra.llm.complete = complete
    out = ra.extract_and_classify(text=SOURCE, requirement_types=["Principle"])
    rows = {r["requirement_local_id"]: r for r in out["requirements"]}
    assert rows["R0001"]["quote_verified"] is True and rows["R0001"]["id_occurrence"] == 1
    assert rows["R0001"]["quote"] == "report every account to the authority"
    assert rows["R0002"]["quote_verified"] is False and "id_sentence" not in rows["R0002"]

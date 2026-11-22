"""CHG-008: a caller that has already split the regulation (UC-108) sends its sections; they are used as given and
every requirement comes back with its section's id. Fakes only."""
import os

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import processor.llm_client as lc
from processor import analysis
from processor.documents import normalize
from tests.test_output_checks import Provider


@pytest.fixture
def provider(monkeypatch):
    def use(**over):
        monkeypatch.setattr(lc.requests, "post", Provider(**over))
        monkeypatch.setattr(lc.time, "sleep", lambda s: None)
    use()
    return use


def _sections(*texts, ids=None):
    ids = ids or [f"art-{i}" for i in range(1, len(texts) + 1)]
    return [{"id": sid, "reference": f"Article {i}", "text": t}
            for i, (sid, t) in enumerate(zip(ids, texts), start=1)]


def _run(docs, **kw):
    return analysis.analyze(docs, ["Reporting"], **kw)


# ------------------------------------------------------------------ input checks --

@pytest.mark.parametrize("sections,error", [
    ("Article 1", "must be a list"),
    ([{"text": "x"}], "needs an id"),
    ([{"id": "", "text": "x"}], "needs an id"),
    ([{"id": True, "text": "x"}], "needs an id"),
    ([{"id": "a", "text": "x"}, {"id": "a", "text": "y"}], "used twice"),
    ([{"id": "a"}], "text must be a string"),
    ([{"id": "a", "text": "x", "reference": 3}], "reference must be a string"),
])
def test_bad_sections_are_the_callers_bug(sections, error):
    with pytest.raises(ValueError, match=error):
        normalize([{"source_document": "d", "sections": sections}])


def test_sections_need_no_text():
    [doc] = normalize([{"source_document": "d", "sections": [{"id": 7, "text": "x"}]}])
    assert doc["sections"] == [{"id": 7, "text": "x"}]


# ------------------------------------------------------------------ ids carried --

def test_small_sections_share_a_chunk_and_each_requirement_gets_its_own_id(provider):
    secs = _sections("The bank shall keep records.", "The bank shall report breaches.",
                     "The bank shall train its staff.", ids=["a1", 2, "a3"])
    out = _run([{"source_document": "main_body", "sections": secs}])
    assert len(out["chunk_texts"]) == 1                              # packed together: one call, as for text
    # the fake model quotes from the heading line down to the full stop: compare the sentence
    assert {r["quote"].split("\n")[-1]: r["section_id"] for r in out["requirements"]} == {
        "The bank shall keep records.": "a1", "The bank shall report breaches.": 2,
        "The bank shall train its staff.": "a3"}                    # ids come back as the caller sent them
    assert all(r["source_refs"][0]["section_id"] == r["section_id"] for r in out["requirements"])
    assert not any("review_reasons" in r for r in out["requirements"])
    assert out["reading"][0]["source"] == "caller"
    assert [s["reference"] for s in out["sections"]] == ["a1", "2", "a3"]


def test_sections_are_not_re_split(provider):
    # a heading-like line inside a section stays in that section
    secs = _sections("The bank shall keep records.\nArticle 99\nThe bank shall report breaches.")
    out = _run([{"source_document": "main_body", "sections": secs}])
    assert {r["section_id"] for r in out["requirements"]} == {"art-1"}
    assert out["reading"][0]["sections"] == 1


def test_a_long_section_is_cut_and_every_piece_keeps_its_id(provider):
    long = " ".join(f"The bank shall do task number {k} every month." for k in range(1, 120))
    out = _run([{"source_document": "main_body", "sections": _sections("The bank shall keep records.", long)}])
    assert len(out["chunk_texts"]) > 2
    ids = [r["section_id"] for r in out["requirements"]]
    assert ids.count("art-1") == 1 and ids.count("art-2") == 119


def test_a_section_without_a_reference_still_gets_its_id(provider):
    out = _run([{"source_document": "main_body",
                 "sections": [{"id": "s1", "text": "The bank shall keep records."}]}])
    [r] = out["requirements"]
    assert r["section_id"] == "s1"


def test_an_unverified_quote_takes_the_best_matching_section_and_is_flagged(provider):
    def extract(prompt):
        return {"r": [{"t": "The bank shall report breaches.", "s": "Article 2", "a": "the bank", "n": "mandatory",
                       "c": "", "x": [], "p": "p", "q": "the bank must report all breaches it finds"}]}
    provider(extract=extract, quote=lambda p: {"q": []})
    secs = _sections("The bank shall keep records.", "The bank shall report breaches to the regulator.")
    [r] = _run([{"source_document": "main_body", "sections": secs}])["requirements"]
    assert r["quote_verified"] is False and r["section_id"] == "art-2"
    assert "section_id: from the wording, the quote isn't in one section" in r["review_reasons"]


def test_a_failed_chunk_names_the_callers_ids(provider):
    provider(extract=lambda p: "not json")
    out = _run([{"source_document": "main_body",
                 "sections": _sections("The bank shall keep records.", "The bank shall report.")}])
    [f] = [f for f in out["failed"] if f["step"] == "extraction"]
    assert f["reference"] == "art-1, art-2"


def test_a_bundle_can_mix_sections_and_text(provider):
    out = _run([{"source_document": "a", "sections": _sections("The bank shall keep records.")},
                {"source_document": "b", "text": "Article 1. The bank shall report breaches."}])
    by_doc = {r["source_document"]: r for r in out["requirements"]}
    assert by_doc["a"]["section_id"] == "art-1" and "section_id" not in by_doc["b"]
    assert [r["source"] for r in out["reading"]] == ["caller", "text"]


def test_caller_sections_are_cleaned_too(provider):
    out = _run([{"source_document": "main_body",
                 "sections": _sections("The bank​ shall keep records.")}])
    assert out["reading"][0]["cleaning"] == {"zero_width": 1}
    assert out["requirements"][0]["quote"].endswith("\nThe bank shall keep records.")


# ------------------------------------------------------------- previous version --

def test_the_previous_version_is_matched_by_id(provider):
    old = _sections("The bank shall keep records.", "The bank shall report breaches.")
    new = _sections("The bank shall keep records.", "The bank shall report breaches within 3 days.")
    out = _run([{"source_document": "main_body", "sections": new}],
               previous_documents=[{"source_document": "main_body", "sections": old}])
    assert {s["reference"]: s["status"] for s in out["sections"]} == {"art-1": "unchanged", "art-2": "changed"}


def test_a_classification_failure_names_the_callers_id(provider):
    provider(classify=lambda p: "not json")
    out = _run([{"source_document": "main_body", "sections": _sections("The bank shall keep records.")}])
    [f] = [f for f in out["failed"] if f["step"] == "classification"]
    assert f["reference"] == "art-1"

"""CHG-009: a quote not found is asked for once more, then flagged, never dropped;
each section is analysed in its own language. Fakes only: no model, no network."""
import json
import os

os.environ.setdefault("OPENROUTER_API_KEY", "test")

from processor.activity_analyzer import ActivityAnalyzer
from tests.fake_provider import block
from processor.requirement_analyzer import RequirementAnalyzer, _section_language

EN = ("Article 1. The bank shall report every suspicious transaction to the authority "
      "within three days of detecting it.")
AR = "المادة 1. يجب على البنك أن يبلغ الهيئة عن كل عملية مشبوهة خلال ثلاثة أيام من اكتشافها."
EN_REQ = "The bank must report suspicious transactions within three days."
AR_REQ = "يجب على البنك إبلاغ الهيئة عن العمليات المشبوهة خلال ثلاثة أيام."


def _req(t, q):
    return {"t": t, "s": "Article 1", "a": "the bank", "n": "mandatory", "c": "", "x": [],
            "p": "Reporting", "q": q}


class Fake:
    """Answers each kind of call; records every prompt by kind."""

    def __init__(self, extract, quote=None, fail_quote=False):
        self.extract, self.quote, self.fail_quote = extract, quote, fail_quote
        self.prompts = {"extract": [], "quote": [], "classify": [], "dupcheck": []}

    def __call__(self, step, prompt, **kw):
        if step == "req-extract" and "<extraction_rules>" in prompt:
            self.prompts["extract"].append(prompt)
            return json.dumps({"r": self.extract(prompt, len(self.prompts["extract"]))})
        if step == "req-extract":
            self.prompts["quote"].append(prompt)
            if self.fail_quote:
                raise RuntimeError("timeout")
            return json.dumps({"q": self.quote(prompt)})
        if step == "req-classify":
            self.prompts["classify"].append(prompt)
            ids = [s["i"] for s in json.loads(block(prompt, "statements"))]
            return json.dumps({"r": [{"i": i, "y": "Principle", "h": "h", "d": "OBL", "w": ""}
                                     for i in ids]})
        self.prompts["dupcheck"].append(prompt)
        return json.dumps({"d": []})


def _run(fake, **kw):
    ra = RequirementAnalyzer()
    ra.llm.complete = fake
    kw.setdefault("text", EN)
    return ra.extract_and_classify(requirement_types=["Principle"], **kw)


# ---------------------------------------------------------------- quotes --

def test_a_quote_found_on_the_second_ask_is_verified():
    fake = Fake(lambda p, n: [_req(EN_REQ, "an invented sentence")],
                quote=lambda p: [{"i": "1", "q": "report every suspicious transaction"}])
    row = _run(fake)["requirements"][0]
    assert len(fake.prompts["quote"]) == 1
    assert row["quote_verified"] is True and row["quote"] == "report every suspicious transaction"
    assert row["needs_manual_review"] is False and "review_reasons" not in row


def test_a_quote_still_missing_is_flagged_and_kept():
    fake = Fake(lambda p, n: [_req(EN_REQ, "an invented sentence")],
                quote=lambda p: [{"i": "1", "q": "another invented sentence"}])
    rows = _run(fake)["requirements"]
    assert len(rows) == 1
    assert rows[0]["quote_verified"] is False
    assert rows[0]["needs_manual_review"] is True
    assert rows[0]["review_reasons"] == ["quote not found"]


def test_no_extra_call_when_every_quote_is_found():
    fake = Fake(lambda p, n: [_req(EN_REQ, "report every suspicious transaction")])
    _run(fake)
    assert fake.prompts["quote"] == []


def test_a_failed_second_ask_keeps_and_flags_the_requirement():
    fake = Fake(lambda p, n: [_req(EN_REQ, "an invented sentence")], fail_quote=True)
    rows = _run(fake)["requirements"]
    assert len(rows) == 1 and rows[0]["review_reasons"] == ["quote not found"]


def test_only_the_unfound_quotes_are_asked_for():
    fake = Fake(lambda p, n: [_req(EN_REQ, "report every suspicious transaction"),
                              _req("The bank must act within three days.", "invented")],
                quote=lambda p: [{"i": "1", "q": "within three days of detecting it"}])
    rows = _run(fake)["requirements"]
    asked = json.loads(block(fake.prompts["quote"][0], "statements"))
    assert [s["t"] for s in asked] == ["The bank must act within three days."]
    assert all(r["quote_verified"] for r in rows)


# -------------------------------------------------------------- language --

def _bundle_extract(prompt, n):
    return [_req(AR_REQ, "يجب على البنك أن يبلغ الهيئة")] if "المادة" in prompt else \
           [_req(EN_REQ, "report every suspicious transaction")]


def test_each_section_is_asked_in_its_own_language():
    fake = Fake(_bundle_extract)
    out = _run(fake, documents=[{"source_document": "main_body", "text": EN},
                                {"source_document": "annex.pdf", "text": AR}])
    by_doc = {r["source_document"]: r["language"] for r in out["requirements"]}
    assert by_doc == {"main_body": "English", "annex.pdf": "Arabic"}
    named = sorted("is in Arabic" in p for p in fake.prompts["extract"])
    assert named == [False, True]


def test_sections_of_one_document_each_get_their_own_language():
    # Detected over the whole document, this one is English (its start is English).
    doc = ("Article 1. " + " ".join([EN.split(". ", 1)[1]] * 30) + "\n\n"
           + "المادة 2. " + " ".join([AR.split(". ", 1)[1]] * 30))
    fake = Fake(_bundle_extract)
    out = _run(fake, text=doc)
    assert sorted(r["language"] for r in out["requirements"]) == ["Arabic", "English"]


def test_classification_batches_are_split_by_language():
    fake = Fake(_bundle_extract)
    _run(fake, documents=[{"source_document": "main_body", "text": EN},
                          {"source_document": "annex.pdf", "text": AR}])
    langs = sorted(p.split("The document is in ", 1)[1].split(".", 1)[0]
                   for p in fake.prompts["classify"])
    assert langs == ["Arabic", "English"]


def test_a_section_answered_in_another_language_is_asked_once_more():
    fake = Fake(lambda p, n: [_req(EN_REQ, "يجب على البنك أن يبلغ الهيئة")] if n == 1 else
                             [_req(AR_REQ, "يجب على البنك أن يبلغ الهيئة")])
    rows = _run(fake, text=AR)["requirements"]
    assert len(fake.prompts["extract"]) == 2
    assert "Every field must be in Arabic" in fake.prompts["extract"][1]
    assert rows[0]["description"] == AR_REQ


def test_a_second_answer_in_another_language_is_kept():
    fake = Fake(lambda p, n: [_req(EN_REQ, "يجب على البنك أن يبلغ الهيئة")])
    rows = _run(fake, text=AR)["requirements"]
    assert len(fake.prompts["extract"]) == 2           # asked once more, not again
    assert len(rows) == 1 and rows[0]["quote_verified"] is True


def test_an_unsure_section_takes_its_documents_language():
    assert _section_language("short", "ar") == "ar"                       # too short to tell
    assert _section_language(EN, "ar") == "en"


def test_activities_follow_their_sections_language():
    aa = ActivityAnalyzer()
    seen = []

    def complete(step, prompt, **kw):
        seen.append(prompt.split("The document is in ", 1)[1].split(".", 1)[0])
        ids = [s["i"] for s in json.loads(block(prompt, "requirements"))]
        return json.dumps({"a": [{"i": i, "n": False, "w": "info"} for i in ids]})
    aa.llm.complete = complete
    aa.design_activities(
        [{"requirement_local_id": "R1", "chunk_id": 0, "description": EN_REQ, "language": "English"},
         {"requirement_local_id": "R2", "chunk_id": 1, "description": AR_REQ, "language": "Arabic"}],
        {0: EN, 1: AR})
    assert sorted(seen) == ["Arabic", "English"]

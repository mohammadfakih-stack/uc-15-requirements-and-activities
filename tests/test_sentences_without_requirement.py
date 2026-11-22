"""CHG-035 element 5 (OI-33): a 'shall/must' sentence the gap check judged to give no requirement is recorded, so an
unchanged section holding it isn't re-analysed every run; a real gap still is. In-memory store and fakes only."""
import os

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import processor.llm_client as lc
from processor import analysis
from processor import requirement_analyzer as ra
from processor.requirement_ids import sentence_key
from storage.mssql_repo import MSSQLRepository
from storage.requirement_activity_sync import sync_requirements_and_activities
from tests.test_output_checks import Provider, _block
from tests.test_requirement_activity_spans import FakeRepo

REPORT = "The bank shall report every breach."
DECREE = "The Minister of Finance shall execute this decree."
TEXT = f"Article 1. {REPORT} {DECREE}"
PROMPTS = []


@pytest.fixture
def provider(monkeypatch):
    def use(gap):
        PROMPTS.clear()
        inner = Provider(extract=lambda p: {"r": [{"t": REPORT, "s": "Article 1", "a": "the bank", "n": "mandatory",
                                                   "c": "", "x": [], "p": "p", "q": REPORT}]},
                         gap=gap)

        def post(url, json=None, **kw):
            PROMPTS.append(json["messages"][-1]["content"])
            return inner(url, json=json, **kw)
        monkeypatch.setattr(lc.requests, "post", post)
        monkeypatch.setattr(lc.time, "sleep", lambda s: None)
    return use


def _not_a_requirement(p):
    import json
    return {"g": [{"i": s["i"], "r": False, "k": "other", "w": "an enacting formula"}
                  for s in json.loads(_block(p, "sentences"))]}


class Store:
    """Storage on the in-memory database, with the element 5 read."""

    def __init__(self):
        self.repo = FakeRepo()

    def requirement_types(self):
        return ["Reporting"]

    def saved_model(self):
        return None

    def open_requirement_keys(self, regulation_id):
        return set(self.repo.get_current_requirements(regulation_id))

    def sentences_without_requirement(self, regulation_id):
        return self.repo.get_sentences_without_requirement(regulation_id)

    def usage_recorder(self, *a):
        return lambda u: None

    def save(self, regulation_id, version_id, requirements, activities, **kw):
        return sync_requirements_and_activities(self.repo, regulation_id, version_id, requirements, activities, **kw)


def _extractions():
    return sum("<extraction_rules>" in p for p in PROMPTS)


def _run(store, previous=None):
    return analysis.analyze([{"source_document": "main_body", "text": TEXT}], ["Reporting"], storage=store,
                            regulation_id=7, version_id=2 if previous else 1,
                            previous_documents=[{"source_document": "main_body", "text": previous}] if previous
                            else None)


def test_the_decree_line_is_recorded_and_its_unchanged_section_is_skipped_next_run(provider):
    provider(_not_a_requirement)
    store = Store()
    first = _run(store)
    [rec] = first["sentences_without_requirement"]
    assert rec["sentence_key"] == sentence_key("main_body", ra._match_form(DECREE), 1)
    assert rec["reason"] == "gap check: not a requirement (other)"
    assert first["save"]["sentences_recorded"] == 1
    PROMPTS.clear()
    second = _run(store, previous=TEXT)                          # nothing changed
    assert _extractions() == 0 and second["save"]["requirements_carried"] == 1


def test_without_the_record_the_same_section_is_re_analysed_every_run(provider):
    # what OI-33 was about: drop the record and the decree line counts as a gap again
    provider(_not_a_requirement)
    store = Store()
    _run(store)
    store.repo.quiet.clear()
    PROMPTS.clear()
    _run(store, previous=TEXT)
    assert _extractions() == 1


def test_nothing_is_recorded_from_a_section_whose_gap_check_failed(provider):
    provider(lambda p: "not json")
    out = _run(Store())
    assert out["sentences_without_requirement"] == [] and out["save"]["sentences_recorded"] == 0


def test_a_real_gap_still_triggers_a_re_analysis(provider):
    provider(_not_a_requirement)
    store = Store()
    _run(store)
    for span in store.repo.requirement_spans:                    # the report requirement is gone from the store
        span["superseded_in_version_id"] = 1
    PROMPTS.clear()
    _run(store, previous=TEXT)
    assert _extractions() == 1


def test_a_changed_sentence_no_longer_matches_its_record():
    assert sentence_key("main_body", ra._match_form(DECREE), 1) != sentence_key(
        "main_body", ra._match_form("The Minister of Finance shall execute this law."), 1)
    stored = {sentence_key("main_body", ra._match_form(DECREE), 1)}
    assert ra._uncovered_by_stored("main_body", f"Article 1. {DECREE}", stored) == 0
    assert ra._uncovered_by_stored("main_body", "Article 1. The Minister of Finance shall execute this law.",
                                   stored) == 1


def test_recorded_once_per_regulation_and_the_real_repo_inserts_only_when_absent():
    repo = FakeRepo()
    rec = [{"sentence_key": "abcdef0123", "reason": "gap check: not a requirement (other)"}]
    assert sync_requirements_and_activities(repo, 7, 1, [], [], sentences_without_requirement=rec)[
        "sentences_recorded"] == 1
    assert sync_requirements_and_activities(repo, 7, 2, [], [], sentences_without_requirement=rec)[
        "sentences_recorded"] == 0

    class Cur:
        rowcount, sql = 1, []

        def execute(self, sql, params=()):
            Cur.sql.append(sql)

    class Conn:
        def cursor(self):
            return Cur()

        def commit(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *e):
            return False
    real = MSSQLRepository({"driver": "x", "server": "x", "database": "x"})
    real._connect = lambda *a, **k: Conn()
    assert real.record_sentence_without_requirement(7, 1, "abcdef0123", "x") is True
    assert "WHERE NOT EXISTS" in Cur.sql[-1] and "SentenceWithoutRequirement" in Cur.sql[-1]

"""CHG-006: the analysis core with storage on (saved model, usage, save) and off
(nothing stored, no database code loaded), for both layers. Fakes only."""
import ast
import json
import os
import pathlib
import subprocess
import sys

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import uc15
import processor.llm_client as lc
from processor import analysis, llm_config, llm_models
from storage import llm_settings
from tests.fake_provider import fake_post
from tests.test_llm_model_and_usage import _Cur, _repo

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT = "Article 1. The bank shall report every suspicious transaction within three days."
DOCS = [{"source_document": "main_body", "text": TEXT}]


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    monkeypatch.setattr(lc.requests, "post", fake_post)


class FakeStorage:
    def __init__(self, saved=None):
        self.saved, self.usage, self.saves = saved or {"default": "saved/model"}, [], []

    def saved_model(self):
        return self.saved

    def requirement_types(self):
        return ["Reporting"]

    def usage_recorder(self, step, regulation_id, version_id):
        return lambda u: self.usage.append((step, regulation_id, version_id, u["model"]))

    def save(self, regulation_id, version_id, requirements, activities, failed=None,
             sentence_keys=None, selection=False, flagged_sections=None,
             sentences_without_requirement=None):
        self.saves.append((regulation_id, version_id, requirements, activities))
        self.failed = failed
        return {"complete": True}


# ------------------------------------------------------------- storage on --

def test_full_run_with_storage_uses_the_saved_model_records_usage_and_saves():
    st = FakeStorage()
    out = analysis.analyze(DOCS, ["Reporting"], storage=st, regulation_id=7, version_id=9)
    assert out["llm"]["requirements"]["models"]["req-extract"] == "saved/model"
    assert out["llm"]["activities"]["models"]["activity-design"] == "saved/model"
    assert {s for s, *_ in st.usage} == {"requirements", "activities"}
    assert all((r, v) == (7, 9) for _, r, v, _ in st.usage)
    (reg, ver, reqs, acts), = st.saves
    assert (reg, ver) == (7, 9) and len(reqs) == 1 and acts[0]["activity_needed"] is True
    assert out["save"] == {"complete": True}


def test_an_explicit_model_beats_the_saved_one():
    out = analysis.analyze(DOCS, ["Reporting"], model="other/model", storage=FakeStorage(),
                           regulation_id=7, version_id=9)
    assert out["llm"]["requirements"]["models"]["req-extract"] == "other/model"


def test_the_saved_model_is_read_once_per_run_even_if_changed_mid_run():
    class Switching(FakeStorage):
        reads = 0

        def saved_model(self):
            self.reads += 1
            return {"default": "first/model" if self.reads == 1 else "second/model"}

    st = Switching()
    out = analysis.analyze(DOCS, ["Reporting"], storage=st, regulation_id=7, version_id=9)
    assert st.reads == 1
    assert out["llm"]["requirements"]["models"]["req-extract"] == "first/model"
    assert out["llm"]["activities"]["models"]["activity-design"] == "first/model"


def test_saving_needs_the_regulation_and_version_ids():
    st = FakeStorage()
    with pytest.raises(ValueError):
        analysis.analyze(DOCS, ["Reporting"], storage=st, regulation_id=7)
    assert st.usage == [] and st.saves == []            # stopped before any call


def test_each_layer_alone_records_usage_but_saves_nothing():
    st = FakeStorage()
    stage_a = analysis.analyze_requirements(DOCS, ["Reporting"], storage=st)
    stage_b = analysis.design_activities(stage_a["requirements"], stage_a["chunk_texts"], storage=st)
    assert stage_b["activities"][0]["activity_needed"] is True
    assert {s for s, *_ in st.usage} == {"requirements", "activities"}
    assert st.saves == []


# ------------------------------------------------------------ storage off --

def test_without_storage_nothing_is_saved_and_the_record_is_returned():
    out = analysis.analyze(DOCS, ["Reporting"])
    assert out["save"] is None and len(out["requirements"]) == 1
    assert out["llm"]["requirements"]["usage"]["total"]["calls"] >= 2


def test_the_core_imports_no_storage_code():
    for path in (ROOT / "processor").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                     [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not any(n == "storage" or n.startswith("storage.") or n == "pyodbc"
                           for n in names), f"{path.name} imports {names}"


def test_with_storage_off_no_database_code_is_loaded(tmp_path):
    cfg = tmp_path / "uc15.yml"
    cfg.write_text("storage: {enabled: false}\n")
    script = f"""
import json, sys
sys.modules["pyodbc"] = None                 # any import of the driver would fail
import uc15
uc15.CONFIG_PATH = {str(cfg)!r}
import processor.llm_client as lc
from tests.fake_provider import fake_post
lc.requests.post = fake_post
out = uc15.analyze([{{"source_document": "main_body", "text": {TEXT!r}}}], ["Reporting"])
loaded = sorted(m for m in sys.modules if m.startswith("storage"))
print(json.dumps({{"save": out["save"], "requirements": len(out["requirements"]), "loaded": loaded}}))
"""
    env = {**os.environ, "OPENROUTER_API_KEY": "test", "HF_HUB_OFFLINE": "1"}
    r = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, capture_output=True,
                       text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out == {"save": None, "requirements": 1, "loaded": []}


# ---------------------------------------------------------- the switch --

@pytest.mark.parametrize("content, expected", [
    (None, False), ("", False), ("storage: {}\n", False),
    ("storage: {enabled: true}\n", True), ("storage: {enabled: false}\n", False)])
def test_storage_is_off_unless_the_file_turns_it_on(tmp_path, monkeypatch, content, expected):
    path = tmp_path / "uc15.yml"
    if content is not None:
        path.write_text(content)
    monkeypatch.setattr(uc15, "CONFIG_PATH", str(path))
    assert uc15.storage_enabled() is expected


@pytest.mark.parametrize("content", ["storage: {enabled: maybe}\n", "storage: {on: true}\n",
                                     "storage: {enabled: true}\nother: 1\n"])
def test_a_bad_switch_is_refused(tmp_path, monkeypatch, content):
    path = tmp_path / "uc15.yml"
    path.write_text(content)
    monkeypatch.setattr(uc15, "CONFIG_PATH", str(path))
    with pytest.raises(ValueError):
        uc15.storage_enabled()


def test_the_example_file_keeps_storage_off(monkeypatch):
    monkeypatch.setattr(uc15, "CONFIG_PATH", str(ROOT / "config" / "uc15.example.yml"))
    assert uc15.storage_enabled() is False


def test_uc15_passes_the_configured_storage(monkeypatch):
    st = FakeStorage()
    monkeypatch.setattr(uc15, "open_storage", lambda: st)
    uc15.analyze(DOCS, ["Reporting"], regulation_id=7, version_id=9)
    assert len(st.saves) == 1


# ------------------------------------------- only the text is required (CHG-007) --

def _types_seen(monkeypatch):
    seen = []
    real = analysis.RequirementAnalyzer.extract_and_classify

    def spy(self, *a, **kw):
        seen.append(kw["requirement_types"])
        return real(self, *a, **kw)
    monkeypatch.setattr(analysis.RequirementAnalyzer, "extract_and_classify", spy)
    return seen


def test_with_storage_the_types_come_from_the_table(monkeypatch):
    seen = _types_seen(monkeypatch)
    monkeypatch.setattr(uc15, "open_storage", lambda: FakeStorage())
    uc15.analyze(DOCS, regulation_id=7, version_id=9)                   # text only
    analysis.analyze_requirements(DOCS, storage=FakeStorage())          # the core alone reads them too
    assert seen == [["Reporting"], ["Reporting"]]


def test_with_storage_off_the_types_come_from_config_else_the_built_in_copy(tmp_path, monkeypatch):
    seen = _types_seen(monkeypatch)
    cfg = tmp_path / "uc15.yml"
    monkeypatch.setattr(uc15, "CONFIG_PATH", str(cfg))
    cfg.write_text("storage: {enabled: false}\n")
    out = uc15.analyze(DOCS)
    assert out["save"] is None and seen[-1] == uc15.DEFAULT_REQUIREMENT_TYPES
    assert len(uc15.DEFAULT_REQUIREMENT_TYPES) == 14 and "Governance" not in uc15.DEFAULT_REQUIREMENT_TYPES
    cfg.write_text("storage: {enabled: false}\nrequirement_types: [Reporting, Review]\n")
    uc15.analyze_requirements(DOCS)
    assert seen[-1] == ["Reporting", "Review"]


def test_the_example_file_lists_the_tables_types(monkeypatch):
    monkeypatch.setattr(uc15, "CONFIG_PATH", str(ROOT / "config" / "uc15.example.yml"))
    assert uc15.configured_requirement_types() == uc15.DEFAULT_REQUIREMENT_TYPES


@pytest.mark.parametrize("requested", [["Governance"], ["Reporting", "Licensing"], []])
def test_a_caller_list_with_a_name_not_in_the_table_is_refused(monkeypatch, requested):
    # OI-28: the table stays the one list; OI-27: an unknown name would be saved with no type
    st = FakeStorage()
    monkeypatch.setattr(uc15, "open_storage", lambda: st)
    with pytest.raises(ValueError):
        uc15.analyze(DOCS, requested, regulation_id=7, version_id=9)
    assert st.usage == [] and st.saves == []             # refused before any call


def test_a_caller_list_from_the_table_is_used(monkeypatch):
    seen = _types_seen(monkeypatch)
    monkeypatch.setattr(uc15, "open_storage", lambda: FakeStorage())
    uc15.analyze(DOCS, requirement_types=["Reporting"], regulation_id=7, version_id=9)
    assert seen == [["Reporting"]]


@pytest.mark.parametrize("content", ["requirement_types: []\n", "requirement_types: Reporting\n",
                                     "requirement_types: [Reporting, '']\n"])
def test_a_bad_configured_list_is_refused(tmp_path, monkeypatch, content):
    cfg = tmp_path / "uc15.yml"
    cfg.write_text(content)
    monkeypatch.setattr(uc15, "CONFIG_PATH", str(cfg))
    with pytest.raises(ValueError):
        uc15.configured_requirement_types()


def test_the_core_without_storage_still_needs_a_list():
    with pytest.raises(ValueError):
        analysis.analyze_requirements(DOCS)


# ------------------------------------------- model settings (REF-08) --

CATALOGUE = """
providers:
  cloud: {base_url: https://cloud.example/v1}
models:
  big: {provider: cloud, id: vendor/big-1, context_length: 1000}
steps:
  default: big
"""


@pytest.fixture
def catalogue(tmp_path, monkeypatch):
    path = tmp_path / "llm.yml"
    path.write_text(CATALOGUE)
    monkeypatch.setattr(llm_config, "CONFIG_PATH", str(path))
    llm_config.reset()
    yield
    llm_config.reset()


def test_with_a_catalogue_the_model_list_is_the_catalogue(catalogue):
    assert llm_models.list_models() == [{"id": "big", "name": "vendor/big-1", "context_length": 1000,
                                         "prompt_price": None, "completion_price": None}]


class _NewRowCur(_Cur):
    rowcount = 0          # no saved row yet, so set_model inserts one


def test_with_a_catalogue_set_model_refuses_an_unlisted_model(catalogue):
    cur = _NewRowCur()
    with pytest.raises(ValueError):
        llm_settings.set_model(_repo(cur), "vendor/unlisted")
    assert cur.executed == []                            # nothing written
    llm_settings.set_model(_repo(cur), "big")
    assert any("llm_settings" in s for s, _ in cur.executed)


def test_without_a_catalogue_set_model_accepts_any_model(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_config, "CONFIG_PATH", str(tmp_path / "absent.yml"))
    llm_config.reset()
    try:
        cur = _NewRowCur()
        llm_settings.set_model(_repo(cur), "any/model")
        assert any(p == ("any/model",) for _, p in cur.executed)
    finally:
        llm_config.reset()

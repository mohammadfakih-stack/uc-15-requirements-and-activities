"""The API service's hooks into a run (2026-11-22): before_call runs before every model call and may stop the whole
run (llm_client.RunStopped) at any step, with nothing sent for the stopped call; on_usage sees every call's usage
record, alongside the storage's recorder. Fake model, storage off."""
import os

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import processor.llm_client as lc
from processor import analysis
from tests.test_feedback import _needed
from tests.test_output_checks import Provider

TEXT = ("Article 1. The bank shall report every breach. The bank shall keep records for five years.\n"
        "Article 2. The bank must notify the regulator of any change of control.")
TYPES = ["Reporting", "Data Retention"]
SENT = []


@pytest.fixture
def provider(monkeypatch):
    SENT.clear()
    inner = Provider(activity=_needed)

    def post(url, json=None, **kw):
        SENT.append(json["messages"][-1]["content"][:40])
        return inner(url, json=json, **kw)
    monkeypatch.setattr(lc.requests, "post", post)
    monkeypatch.setattr(lc.time, "sleep", lambda s: None)


def _run(hooks):
    return analysis.analyze([{"source_document": "main_body", "text": TEXT}], TYPES, hooks=hooks)


def test_usage_hook_sees_every_call(provider):
    seen = []
    out = _run({"on_usage": seen.append})
    calls = len(out["llm"]["requirements"]["llm_calls"]) + len(out["llm"]["activities"]["llm_calls"])
    assert len(seen) == calls == len(SENT) > 3


def test_a_stop_at_any_call_stops_the_whole_run_and_sends_nothing_more(provider):
    total = len(_run(None)["llm"]["requirements"]["llm_calls"]) + 1          # + the activity call
    for stop_at in range(total):
        SENT.clear()
        count = {"n": 0}

        def before(client):
            if count["n"] == stop_at:
                raise lc.RunStopped("cancelled")
            count["n"] += 1
        with pytest.raises(lc.RunStopped):
            _run({"before_call": before})
        assert len(SENT) == stop_at, stop_at                               # the stopped call was never sent


def test_before_call_is_given_the_client_so_its_host_can_be_checked(provider):
    hosts = set()
    _run({"before_call": lambda c: hosts.add(c.provider.base_url)})
    assert hosts and all(h.startswith("http") for h in hosts)

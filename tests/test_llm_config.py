import os
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import processor.llm_client as lc
from processor import llm_config
from processor.activity_analyzer import ActivityAnalyzer
from processor.requirement_analyzer import RequirementAnalyzer

CONFIG = """
providers:
  cloud:
    base_url: https://cloud.example/v1
    api_key_env: OPENROUTER_API_KEY
    timeout: 30
    parallel: 3
    headers: {X-Title: Cloud}
    request_extra: {usage: {include: true}, shared: provider}
  local:
    base_url: http://localhost:8000/v1/
    timeout: 600
    parallel: 1
models:
  big:
    provider: cloud
    id: vendor/big-1
    pin: {provider: {order: [X]}}
  small:
    provider: cloud
    id: vendor/small-1
    json_mode: false
    request_extra: {shared: model}
  thinker:
    provider: local
    id: Org/Thinker-7B
    strip_think: true
    request_extra: {chat_template_kwargs: {enable_thinking: false}}
steps:
  default: big
  req-classify: small
"""


@pytest.fixture
def config(tmp_path, monkeypatch):
    def use(text=CONFIG):
        path = tmp_path / "llm.yml"
        path.write_text(text, encoding="utf-8")
        monkeypatch.setattr(llm_config, "CONFIG_PATH", str(path))
        llm_config.reset()
        return llm_config.get_config()
    yield use
    llm_config.reset()


@pytest.fixture(autouse=True)
def no_config_file(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_config, "CONFIG_PATH", str(tmp_path / "absent.yml"))
    llm_config.reset()
    yield
    llm_config.reset()


def _reply(content="{}", finish="stop", usage=None):
    r = MagicMock(status_code=200)
    r.json.return_value = {"model": "served/model", "provider": "Up",
                           "choices": [{"finish_reason": finish, "message": {"content": content}}],
                           "usage": usage if usage is not None else
                           {"prompt_tokens": 10, "completion_tokens": 4, "cost": 0.5}}
    return r


def _capture(monkeypatch, reply=None):
    sent = []

    def post(url, headers=None, json=None, timeout=None):
        sent.append({"url": url, "headers": headers, "body": json, "timeout": timeout})
        return reply or _reply()
    monkeypatch.setattr(lc.requests, "post", post)
    return sent


# ------------------------------------------------------------- loading --

def test_no_file_accepts_any_model_as_before():
    assert lc.LLMClient(model="any/model").model == "any/model"


def test_file_refuses_a_model_outside_the_catalogue(config):
    config()
    with pytest.raises(ValueError, match="not in the catalogue"):
        lc.LLMClient(model="any/model")


def test_id_resolves_to_its_catalogue_name(config):
    config()
    assert lc.LLMClient(model="vendor/small-1").entry.name == "small"


@pytest.mark.parametrize("change, message", [
    (("id: vendor/big-1", "id: ~vendor/big-latest"), "pinned version"),
    (("id: vendor/big-1", "id: vendor/big:latest"), "pinned version"),
    (("strip_think: true", "strip_thinks: true"), "unknown setting"),
    (("req-classify: small", "req-classify: missing"), "not in models"),
    (("default: big", "fallback: big"), "steps.default is required"),
    (("provider: local", "provider: nowhere"), "unknown provider"),
])
def test_bad_files_fail_on_load(config, change, message):
    with pytest.raises(ValueError, match=message):
        config(CONFIG.replace(*change))


# ------------------------------------------------------------- request --

def test_json_mode_only_for_models_that_support_it(config):
    config()
    assert "response_format" in lc.LLMClient(model="big")._build_payload("x", 0.1, 10, True)
    assert "response_format" not in lc.LLMClient(model="small")._build_payload("x", 0.1, 10, True)


def test_model_request_extra_merges_over_the_providers(config):
    config()
    payload = lc.LLMClient(model="small")._build_payload("x", 0.1, 10, False)
    assert payload["shared"] == "model" and payload["usage"] == {"include": True}


def test_pin_sent_only_on_deterministic_calls(config):
    config()
    assert "provider" in lc.LLMClient(model="big")._build_payload("x", 0.1, 10, False)
    plain = lc.LLMClient(model="big", deterministic=False)._build_payload("x", 0.1, 10, False)
    assert "provider" not in plain


def test_local_provider_gets_no_key_and_no_openrouter_fields(config, monkeypatch):
    config()
    sent = _capture(monkeypatch)
    lc.LLMClient(model="thinker").complete("x")
    req = sent[0]
    assert req["url"] == "http://localhost:8000/v1/chat/completions"
    assert req["headers"] == {"Content-Type": "application/json"}
    assert "usage" not in req["body"] and req["timeout"] == 600
    assert req["body"]["seed"] == lc._SEED and req["body"]["top_p"] == 1


def test_explicit_title_replaces_only_a_header_the_provider_has(config, monkeypatch):
    config()
    sent = _capture(monkeypatch)
    lc.LLMClient(model="big", title="Mine", referer="http://me").complete("x")
    lc.LLMClient(model="thinker", title="Mine").complete("x")
    assert sent[0]["headers"]["X-Title"] == "Mine" and "HTTP-Referer" not in sent[0]["headers"]
    assert "X-Title" not in sent[1]["headers"]


def test_each_provider_has_its_own_concurrency_limit(config):
    cfg = config()
    assert cfg.providers["cloud"].semaphore is not cfg.providers["local"].semaphore
    assert cfg.providers["local"].semaphore._value == 1


# -------------------------------------------------------------- result --

def test_result_carries_the_calls_record(config, monkeypatch):
    config()
    _capture(monkeypatch, _reply("<think>hmm</think>\n{\"a\": 1}"))
    res = lc.LLMClient(model="thinker").complete_result("x")
    assert res.text == '{"a": 1}'
    assert (res.model, res.model_id, res.provider, res.upstream) == \
        ("thinker", "served/model", "local", "Up")
    assert (res.prompt_tokens, res.completion_tokens, res.attempts) == (10, 4, 1)
    assert res.output_sha256 == lc._sha256("<think>hmm</think>\n{\"a\": 1}")
    again = lc.LLMClient(model="thinker").complete_result("x")
    assert again.input_sha256 == res.input_sha256


def test_truncated_call_still_carries_its_result(monkeypatch):
    _capture(monkeypatch, _reply(finish="length"))
    with pytest.raises(lc.TruncatedResponseError) as e:
        lc.LLMClient().complete("x")
    assert e.value.result.completion_tokens == 4


def test_on_usage_fires_even_without_usage_in_the_reply(monkeypatch):
    _capture(monkeypatch, _reply(usage={}))
    seen = []
    c = lc.LLMClient()
    c.on_usage = seen.append
    c.complete("x")
    (u,) = seen
    assert {k: u[k] for k in ("model", "provider", "prompt_tokens", "completion_tokens",
                              "cached_tokens", "cost")} == {
        "model": "served/model", "provider": "Up", "prompt_tokens": None,
        "completion_tokens": None, "cached_tokens": None, "cost": None}
    # CHG-005: the call's record rides along for llm_usage
    assert (u["model_name"], u["provider_name"], u["attempts"], u["finish_reason"]) == (
        lc.DEFAULT_MODEL, "openrouter", 1, "stop")
    assert len(u["input_sha256"]) == len(u["output_sha256"]) == 64


# --------------------------------------------------------------- steps --

STEPS = ("req-extract", "req-classify")


def test_config_steps_and_default(config):
    config()
    sc = lc.StepClients(STEPS)
    assert sc.summary()["models"] == {"req-extract": "big", "req-classify": "small"}


def test_one_model_string_covers_every_step(config):
    config()
    assert set(lc.StepClients(STEPS, "thinker").summary()["models"].values()) == {"thinker"}


def test_saved_default_does_not_override_a_configured_step(config):
    config()
    sc = lc.StepClients(STEPS, {"default": "thinker"})
    assert sc.summary()["models"] == {"req-extract": "thinker", "req-classify": "small"}


def test_a_step_override_beats_the_config(config):
    config()
    sc = lc.StepClients(STEPS, {"req-classify": "big"})
    assert sc.summary()["models"]["req-classify"] == "big"


def test_get_model_output_keeps_each_configured_step(config):
    from storage import llm_settings
    config()
    saved = MagicMock()
    cur = saved._get_conn.return_value.__enter__.return_value.cursor.return_value
    cur.fetchone.return_value = ("thinker",)
    sc = lc.StepClients(STEPS, llm_settings.get_model(saved))
    assert sc.summary()["models"] == {"req-extract": "thinker", "req-classify": "small"}
    nothing = MagicMock()                    # no saved row: the config's own steps
    nothing._get_conn.return_value.__enter__.return_value.cursor.return_value.fetchone.return_value = None
    sc = lc.StepClients(STEPS, llm_settings.get_model(nothing))
    assert sc.summary()["models"] == {"req-extract": "big", "req-classify": "small"}


def test_no_file_saved_default_is_used_for_every_step():
    sc = lc.StepClients(STEPS, {"default": "other/model"})
    assert set(sc.summary()["models"].values()) == {"other/model"}


def test_step_clients_record_calls_and_totals(monkeypatch):
    _capture(monkeypatch)
    usage = []
    sc = lc.StepClients(STEPS, on_usage=usage.append)
    sc.complete("req-extract", "x")
    sc.complete("req-classify", "y")
    out = sc.summary()
    assert [c["step"] for c in out["llm_calls"]] == list(STEPS)
    assert "text" not in out["llm_calls"][0]
    assert out["usage"]["total"]["calls"] == 2 and out["usage"]["total"]["prompt_tokens"] == 20
    assert len(usage) == 2
    sc.reset()
    assert sc.summary()["llm_calls"] == []


def test_step_clients_record_a_truncated_call(monkeypatch):
    _capture(monkeypatch, _reply(finish="length"))
    sc = lc.StepClients(STEPS)
    with pytest.raises(lc.TruncatedResponseError):
        sc.complete("req-extract", "x")
    assert sc.summary()["usage"]["req-extract"]["calls"] == 1


# ----------------------------------------------------------- analyzers --

def test_requirement_analyzer_returns_its_llm_record(monkeypatch):
    _capture(monkeypatch)
    out = RequirementAnalyzer().extract_and_classify(
        text="Article 1. The bank shall report.", requirement_types=["Principle"])
    assert set(out["models"]) == {"req-extract", "req-classify", "req-dupcheck", "req-review"}   # CHG-029
    assert out["llm_calls"][0]["step"] == "req-extract"


def test_activity_analyzer_keeps_its_llm_record(monkeypatch):
    _capture(monkeypatch)
    aa = ActivityAnalyzer()
    aa.design_activities([{"requirement_local_id": "R0001", "description": "d", "chunk_id": 0}],
                         {0: "text"})
    assert aa.llm.summary()["llm_calls"][0]["step"] == "activity-design"


def test_callers_set_on_usage_through_client(monkeypatch):
    # pipeline_api.py and orchestrator.py set analyzer.client.on_usage (unchanged callers)
    _capture(monkeypatch)
    seen = []
    record = seen.append
    ra = RequirementAnalyzer(model="deepseek/deepseek-v3.2")
    ra.client.on_usage = record
    assert all(c.on_usage is record for c in ra.llm.clients.values())
    ra.extract_and_classify(text="Article 1. The bank shall report.", requirement_types=["Principle"])
    assert len(seen) == len(ra.llm.summary()["llm_calls"]) >= 1

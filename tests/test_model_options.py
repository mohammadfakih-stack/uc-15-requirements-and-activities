"""Plan item B3: a person picks an extractor and a reviewer from the approved shortlist in config/llm.yml (`options`).
Only listed options; the reviewer from another model family; activities follow the extractor; gemma-4-31b's label
flags off; the result records what ran. Fakes only: the analysis itself is replaced, no model calls."""
import os
import time

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import uc15
from processor import llm_config
from tests.test_api import H, P, ANALYST, DOC, env  # noqa: F401  (env is the API fixture)

CONFIG = """
providers:
  openrouter: {base_url: https://openrouter.ai/api/v1, api_key_env: OPENROUTER_API_KEY}
models:
  deepseek-v3.2: {provider: openrouter, id: deepseek/deepseek-v3.2}
  deepseek-v4.1-flash-1017: {provider: openrouter, id: deepseek/deepseek-v4.1-flash-1017}
  qwen3.7-plus: {provider: openrouter, id: qwen/qwen3.7-plus}
  mistral-small-3.2-24b: {provider: openrouter, id: mistralai/mistral-small-3.2-24b-instruct}
  gemma-4-31b: {provider: openrouter, id: google/gemma-4-31b-it}
options:
  extractors:
    - {model: deepseek-v3.2, label: DeepSeek V3.2, tier: standard, default: true}
    - {model: deepseek-v4.1-flash-1017, label: DeepSeek V4.1 Flash, tier: assisted}
    - {model: qwen3.7-plus, label: Qwen 3.7 Plus, tier: assisted}
  reviewers:
    - {model: mistral-small-3.2-24b, label: Mistral Small 3.2, tier: standard, default: true}
    - {model: gemma-4-31b, label: Gemma 4 31B, tier: alternative, label_flags: false}
steps:
  default: deepseek-v3.2
  req-review: mistral-small-3.2-24b
"""


@pytest.fixture
def options(tmp_path, monkeypatch):
    def use(text=CONFIG):
        path = tmp_path / "llm.yml"
        path.write_text(text, encoding="utf-8")
        monkeypatch.setattr(llm_config, "CONFIG_PATH", str(path))
        llm_config.reset()
        return llm_config.get_config()
    return use


# ------------------------------------------------------------------------------------------------- the config --
def test_the_shortlist_loads_with_families_and_defaults(options):
    cfg = options()
    ex, rv = cfg.options["extractors"], cfg.options["reviewers"]
    assert [(o.model, o.family, o.default) for o in ex] == [
        ("deepseek-v3.2", "deepseek", True), ("deepseek-v4.1-flash-1017", "deepseek", False),
        ("qwen3.7-plus", "qwen", False)]
    assert [(o.model, o.family, o.label_flags) for o in rv] == [
        ("mistral-small-3.2-24b", "mistralai", True), ("gemma-4-31b", "google", False)]


@pytest.mark.parametrize("change, message", [
    (("model: gemma-4-31b, label: Gemma", "model: gemma-9, label: Gemma"), "'gemma-9' is not in models"),
    (("label: Qwen 3.7 Plus, tier: assisted}", "label: Qwen 3.7 Plus, tier: assisted, default: true}"),
     "exactly one entry must be the default"),
    (("  reviewers:", "  judges:"), "unknown role"),
    (("tier: alternative, label_flags: false}", "tier: alternative, label_flags: false, price: 1}"), "unknown setting"),
])
def test_a_bad_shortlist_fails_on_load(options, change, message):
    with pytest.raises(ValueError, match=message):
        options(CONFIG.replace(*change))


def test_without_options_no_choice_is_offered(options):
    assert options(CONFIG.split("options:")[0] + "steps:" + CONFIG.split("steps:")[1]).options == {}


# ---------------------------------------------------------------------------------------------------- the API --
@pytest.fixture
def ran(monkeypatch):
    """Replaces the analysis: records the arguments each job ran with, returns an empty result."""
    seen = []

    def fake(documents, *args, **kwargs):
        seen.append(kwargs)
        return {"status": "completed", "requirements": [], "activities": [], "failed": []}
    monkeypatch.setattr(uc15, "analyze", fake)
    monkeypatch.setattr(uc15, "analyze_requirements", fake)
    return seen


def _start(c, env, **pick):
    return c.post("/v1/analyses", json=dict(DOC, **pick), headers=H(env, "uc2"))


def _result(c, env, job_id):
    end = time.time() + 20
    while time.time() < end:
        body = c.get(f"/v1/analyses/{job_id}", headers=H(env, "uc2")).json()
        if body["state"] not in ("queued", "running"):
            return body
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_the_options_route_lists_the_shortlist(env, options):
    options()
    c = env["make"](analysis_roles=[ANALYST])
    body = c.get("/v1/options", headers=P(env, "ali")).json()
    assert [(o["model"], o["tier"], o["default"]) for o in body["extractors"]] == [
        ("deepseek-v3.2", "standard", True), ("deepseek-v4.1-flash-1017", "assisted", False),
        ("qwen3.7-plus", "assisted", False)]
    assert body["reviewers"][1] == {"model": "gemma-4-31b", "label": "Gemma 4 31B", "tier": "alternative",
                                    "family": "google", "default": False, "label_flags": False}
    assert body["rules"]["reviewer"] == "another model family than the extractor"


def test_no_pick_runs_the_config_as_before(env, options, ran):
    options()
    c = env["make"]()
    job = _start(c, env).json()["job_id"]
    out = _result(c, env, job)
    assert "model" not in ran[0] and "review_labels" not in ran[0] and "options" not in out["result"]


def test_a_pick_sets_every_step_and_activities_follow_the_extractor(env, options, ran):
    options()
    c = env["make"]()
    job = _start(c, env, extractor="deepseek-v4.1-flash-1017", reviewer="gemma-4-31b").json()["job_id"]
    out = _result(c, env, job)
    assert ran[0]["model"] == {"req-extract": "deepseek-v4.1-flash-1017", "req-classify": "deepseek-v4.1-flash-1017",
                               "req-dupcheck": "deepseek-v4.1-flash-1017",
                               "activity-design": "deepseek-v4.1-flash-1017", "req-review": "gemma-4-31b"}
    assert ran[0]["review_labels"] is False                                      # gemma: label flags off
    assert out["result"]["options"] == {"extractor": "deepseek-v4.1-flash-1017", "reviewer": "gemma-4-31b",
                                        "reviewer_label_flags": False}


def test_only_an_extractor_gets_the_default_reviewer(env, options, ran):
    options()
    c = env["make"]()
    _result(c, env, _start(c, env, extractor="qwen3.7-plus").json()["job_id"])
    assert ran[0]["model"]["req-review"] == "mistral-small-3.2-24b" and ran[0]["review_labels"] is True
    _result(c, env, _start(c, env, reviewer="gemma-4-31b").json()["job_id"])
    assert ran[1]["model"]["req-extract"] == "deepseek-v3.2" and ran[1]["model"]["req-review"] == "gemma-4-31b"


def test_the_default_reviewer_steps_aside_for_a_same_family_extractor(env, options, ran):
    options(CONFIG.replace("mistral-small-3.2-24b: {provider: openrouter, id: mistralai/",
                           "mistral-small-3.2-24b: {provider: openrouter, id: qwen/"))   # the default made a Qwen
    c = env["make"]()
    _result(c, env, _start(c, env, extractor="qwen3.7-plus").json()["job_id"])
    assert ran[0]["model"]["req-review"] == "gemma-4-31b"


@pytest.mark.parametrize("pick, message", [
    ({"extractor": "gpt-6-luna"}, "extractor 'gpt-6-luna' is not an offered option"),
    ({"reviewer": "deepseek-v3.2"}, "reviewer 'deepseek-v3.2' is not an offered option"),
    ({"extractor": "deepseek-v3.2", "reviewer": "deepseek-v3.2"}, "is not an offered option"),
])
def test_anything_off_the_shortlist_is_refused_before_a_job_exists(env, options, ran, pick, message):
    options()
    c = env["make"]()
    r = _start(c, env, **pick)
    assert r.status_code == 422 and message in r.json()["error"]
    assert c.get("/v1/analyses", headers=H(env, "uc2")).json()["analyses"] == [] and ran == []


def test_a_same_family_pair_is_refused(env, options, ran):
    options(CONFIG.replace("gemma-4-31b: {provider: openrouter, id: google/", "gemma-4-31b: {provider: openrouter, id: qwen/"))
    c = env["make"]()
    r = _start(c, env, extractor="qwen3.7-plus", reviewer="gemma-4-31b")
    assert r.status_code == 422 and "another model family" in r.json()["error"]


def test_a_service_without_options_refuses_a_pick(env, ran):
    c = env["make"]()                                       # no config/llm.yml: no shortlist
    assert c.get("/v1/options", headers=H(env, "uc2")).json()["extractors"] == []
    r = _start(c, env, extractor="deepseek-v3.2")
    assert r.status_code == 422 and r.json()["error"] == "this service offers no model options"


def test_a_free_model_name_is_still_refused(env, options):
    options()
    c = env["make"]()
    assert _start(c, env, model="deepseek/deepseek-v3.2").status_code == 422

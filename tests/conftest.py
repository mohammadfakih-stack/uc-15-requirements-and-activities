"""Every test runs with storage off, whatever the live config/uc15.yml says (since 2026-12-07 it turns storage on for
UC-15's own database): each test sees a copy of the live file with `storage.enabled: false`, so the suite never
touches a database. A test that points uc15.CONFIG_PATH at its own file still does so. The checks against a real
database are tests/test_sqlserver.py, which switch storage on themselves and need UC15_TEST_DB.

Likewise every test runs without the live config/llm.yml (the model catalogue, steps and shortlist): a test that needs
one writes its own and points processor.llm_config.CONFIG_PATH at it."""
import os

import pytest
import yaml

import uc15
from processor import llm_config


@pytest.fixture(autouse=True)
def _storage_off(tmp_path_factory, monkeypatch):
    raw = {}
    if os.path.exists(uc15.CONFIG_PATH):
        with open(uc15.CONFIG_PATH, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    raw["storage"] = {"enabled": False}
    path = tmp_path_factory.mktemp("config") / "uc15.yml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    monkeypatch.setattr(uc15, "CONFIG_PATH", str(path))


@pytest.fixture(autouse=True)
def _no_live_model_config(tmp_path_factory, monkeypatch):
    monkeypatch.setattr(llm_config, "CONFIG_PATH", str(tmp_path_factory.mktemp("llm") / "absent.yml"))
    llm_config.reset()
    yield
    llm_config.reset()

"""The reader's settings in config/uc15.yml (processor/reader_settings.py, CHG-022 stage B)."""
import os

import pytest

import uc15
from processor import reader_settings as rs


def write(tmp_path, text):
    path = tmp_path / "uc15.yml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_defaults_without_a_file(tmp_path):
    assert rs.load(str(tmp_path / "absent.yml")) == rs.DEFAULTS
    assert rs.DEFAULTS["docling"] is True and rs.DEFAULTS["keep_language"] == "en"


def test_a_section_overrides_only_what_it_names(tmp_path):
    s = rs.load(write(tmp_path, "reader:\n  docling: false\n"))
    assert s["docling"] is False and s["ocr"] is True and s["keep_language"] == "en"


@pytest.mark.parametrize("text, match", [
    ("reader:\n  docling: 'no'\n", "docling must be true or false"),
    ("reader:\n  keep_language: french\n", "keep_language must be one of"),
    ("reader:\n  speed: fast\n", "unknown setting"),
    ("reader:\n  cache_dir: ''\n", "cache_dir"),
])
def test_bad_settings_raise(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        rs.load(write(tmp_path, text))


def test_apply_sets_the_readers_variables(monkeypatch):
    for k in list(os.environ):
        if k.startswith("UC108_"):
            monkeypatch.delenv(k)
    rs.apply(dict(rs.DEFAULTS, docling=False, keep_language="left"))
    assert os.environ["UC108_USE_DOCLING"] == "0" and os.environ["UC108_OCR"] == "1"
    assert os.environ["UC108_PARALLEL_KEEP"] == "left" and os.environ["UC108_AR_LEXICON_LEARN"] == "0"
    assert os.environ["UC108_STORAGE"] == os.path.join(rs.ROOT, ".reader_cache")
    assert os.path.isfile(os.environ["UC108_AR_LEXICON"])          # UC-108's word list ships in core/data


def test_storage_setting_still_reads_with_a_reader_section(tmp_path, monkeypatch):
    monkeypatch.setattr(uc15, "CONFIG_PATH", write(tmp_path, "storage:\n  enabled: false\nreader:\n  ocr: false\n"))
    assert uc15.storage_enabled() is False


def test_offline_by_default_keeps_hugging_face_off(monkeypatch):
    from processor import reader_settings
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(k, raising=False)
    reader_settings.apply(reader_settings.load("no_such_config.yml"))
    import os
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_offline_can_be_switched_off_for_a_first_download(monkeypatch, tmp_path):
    from processor import reader_settings
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(k, raising=False)
    cfg = tmp_path / "uc15.yml"
    cfg.write_text("reader: {offline: false}\n", encoding="utf-8")
    reader_settings.apply(reader_settings.load(str(cfg)))
    import os
    assert "HF_HUB_OFFLINE" not in os.environ


def test_deepseek_is_pinned_to_atlascloud_then_siliconflow_by_default(monkeypatch):
    from processor import llm_config
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    pin = llm_config._from_env().models[llm_config.DEFAULT_MODEL].pin["provider"]
    assert pin == {"order": ["AtlasCloud", "SiliconFlow"], "allow_fallbacks": False, "quantizations": ["fp8"]}
    monkeypatch.setenv("LLM_PROVIDER", "AtlasCloud")
    assert llm_config._from_env().models[llm_config.DEFAULT_MODEL].pin["provider"]["order"] == ["AtlasCloud"]

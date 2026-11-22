"""Settings for UC-108's document reader (`reading/`, `core/`), from config/uc15.yml's `reader:` section (CHG-022).

The reader takes its settings from UC108_* environment variables; apply() sets them from these, so the reader is
configured in one place, UC-15's own config file.
"""
from __future__ import annotations

import os
from typing import Optional

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULTS = {
    "enabled": True,          # read files (PDF, Word) with the reader; false: the document's text is used
    "docling": True,          # Docling's layout model when a file declares no structure (the user, 2026-11-17)
    "ocr": True,              # scanned pages and text in pictures
    "keep_language": "en",    # bilingual side-by-side columns: en (English when there is one) | left | right | both
    "cache_dir": ".reader_cache",   # Docling and OCR results, kept per file; relative to the project folder
    "offline": True,          # models from this machine only, never Hugging Face (UC-15 OI-43): a dropped connection
                              # made Docling fail; false for the first run on a new machine, to download them
}
KEEP = {"en", "left", "right", "both"}
AR_WORDS = os.path.join(ROOT, "core", "data", "ar_words.json")


def load(path: Optional[str] = None) -> dict:
    """The `reader:` section with defaults filled in; unknown keys or wrong types raise ValueError."""
    path = path or os.path.join(ROOT, "config", "uc15.yml")
    raw = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            raw = (yaml.safe_load(f) or {}).get("reader") or {}
    where = f"{os.path.basename(path)} reader"
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"{where}: unknown setting(s) {sorted(unknown)}")
    settings = dict(DEFAULTS, **raw)
    for name in ("enabled", "docling", "ocr", "offline"):
        if not isinstance(settings[name], bool):
            raise ValueError(f"{where}.{name} must be true or false, got {settings[name]!r}")
    if settings["keep_language"] not in KEEP:
        raise ValueError(f"{where}.keep_language must be one of {sorted(KEEP)}, got {settings['keep_language']!r}")
    if not isinstance(settings["cache_dir"], str) or not settings["cache_dir"].strip():
        raise ValueError(f"{where}.cache_dir must be a folder name, got {settings['cache_dir']!r}")
    return settings


def apply(settings: dict) -> None:
    """Set the reader's UC108_* variables from the settings."""
    cache = settings["cache_dir"]
    os.environ.update(
        UC108_STORAGE=cache if os.path.isabs(cache) else os.path.join(ROOT, cache),
        UC108_USE_DOCLING="1" if settings["docling"] else "0",
        UC108_OCR="1" if settings["ocr"] else "0",
        UC108_FIGURE_OCR="1" if settings["ocr"] else "0",
        UC108_PARALLEL_KEEP=settings["keep_language"],
        UC108_AR_LEXICON=AR_WORDS,
        UC108_AR_LEXICON_LEARN="0",    # UC-108's word list is read, never added to from UC-15's files
    )
    if settings.get("offline", DEFAULTS["offline"]):   # read by Docling's child process (it inherits these) and by sentence-transformers
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

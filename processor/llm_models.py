"""The model settings that need no database (CHG-006): the default model, the list of
models a step can use, and OpenRouter's own spend report. The saved model and the
usage tables are in storage/llm_settings.py.
"""
from __future__ import annotations

import os
import time

import requests

from processor import llm_config

MODELS_URL = "https://openrouter.ai/api/v1/models"
_MODELS_TTL = 3600
_models_cache: dict = {"at": 0.0, "models": []}


def default_models() -> dict:
    """{'default': model} from config: the file's steps.default, else LLM_MODEL or
    DEFAULT_MODEL. The analyzers take this shape."""
    return {"default": llm_config.get_config().default}


def check_model(model: str) -> None:
    """Raises ValueError if config/llm.yml exists and `model` isn't in its catalogue."""
    llm_config.get_config().resolve(model)


def list_models(refresh: bool = False) -> list:
    """The models that can be used. With config/llm.yml: its catalogue (id = the
    catalogue name, name = the provider's id; no prices). Without it: OpenRouter's
    public list, cached for an hour; a failed fetch with nothing cached raises, so a
    caller never validates against an empty list."""
    cfg = llm_config.get_config()
    if cfg.from_file:
        return [{"id": m.name, "name": m.id, "context_length": m.context_length,
                 "prompt_price": None, "completion_price": None} for m in cfg.models.values()]
    if not refresh and _models_cache["models"] and \
            time.time() - _models_cache["at"] < _MODELS_TTL:
        return _models_cache["models"]
    try:
        r = requests.get(MODELS_URL, timeout=20)
        r.raise_for_status()
        models = [{"id": m["id"], "name": m.get("name"),
                   "context_length": m.get("context_length"),
                   # USD per token, as strings, straight from OpenRouter
                   "prompt_price": (m.get("pricing") or {}).get("prompt"),
                   "completion_price": (m.get("pricing") or {}).get("completion")}
                  for m in r.json().get("data", [])]
    except Exception:
        if _models_cache["models"]:      # stale beats nothing
            return _models_cache["models"]
        raise
    _models_cache.update(at=time.time(), models=models)
    return models


def openrouter_usage() -> dict:
    """Spend as OpenRouter reports it, for the API key in OPENROUTER_API_KEY.

    /key: this key's usage (total/daily/weekly/monthly) and limit.
    /credits: the account's credits bought and used. Each is fetched on its own
    and a failure is reported under `errors` rather than failing the other.
    This is EVERYTHING that uses the key, not only analysis.
    """
    headers = {"Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY', '')}"}
    out: dict = {"errors": {}}
    for name, path in (("key", "key"), ("credits", "credits")):
        try:
            r = requests.get(f"https://openrouter.ai/api/v1/{path}",
                             headers=headers, timeout=20)
            r.raise_for_status()
            out[name] = r.json().get("data")
        except Exception as e:
            out["errors"][name] = str(e)
    return out

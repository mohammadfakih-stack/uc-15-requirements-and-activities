"""Providers, the tested model catalogue and a model per step, from config/llm.yml.

Without the file, an OpenRouter-only setup is built from the environment, matching
the client's behaviour before the file existed: any model id is accepted.
See config/llm.example.yml for the file's shape.
"""
import os
import threading
from dataclasses import dataclass, field
from typing import Dict, Optional

import yaml
from dotenv import load_dotenv

load_dotenv()

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "config", "llm.yml")

DEFAULT_MODEL = "deepseek/deepseek-v3.2"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

_PROVIDER_KEYS = {"base_url", "api_key_env", "timeout", "parallel", "headers", "request_extra"}
_MODEL_KEYS = {"provider", "id", "context_length", "json_mode", "strip_think",
               "request_extra", "pin"}


@dataclass
class Provider:
    name: str
    base_url: str
    api_key_env: Optional[str] = None
    timeout: int = 180
    parallel: int = 8
    headers: Dict[str, str] = field(default_factory=dict)
    request_extra: dict = field(default_factory=dict)
    semaphore: threading.Semaphore = field(init=False, repr=False)

    def __post_init__(self):
        self.semaphore = threading.Semaphore(self.parallel)

    @property
    def endpoint(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"


@dataclass
class Model:
    name: str
    provider: str
    id: str
    context_length: Optional[int] = None
    json_mode: bool = True
    strip_think: bool = False
    request_extra: dict = field(default_factory=dict)
    pin: Optional[dict] = None


@dataclass
class Option:
    """One shortlist entry a person may pick (plan item B3): a catalogue model offered as an extractor or a reviewer."""
    model: str
    label: str
    tier: str = "standard"
    default: bool = False
    label_flags: bool = True       # a reviewer's label disagreements flag rows (off for gemma-4-31b, 2026-11-29)
    family: str = ""


_OPTION_KEYS = {"model", "label", "tier", "default", "label_flags"}
OPTION_ROLES = ("extractors", "reviewers")


@dataclass
class LLMConfig:
    providers: Dict[str, Provider]
    models: Dict[str, Model]
    steps: Dict[str, str]
    from_file: bool
    # the approved shortlist people may choose from, by role; empty: no choice is offered (plan item B3)
    options: Dict[str, list] = field(default_factory=dict)

    @property
    def default(self) -> str:
        if self.from_file:
            return self.steps["default"]
        return os.getenv("LLM_MODEL") or DEFAULT_MODEL

    def resolve(self, model: Optional[str] = None, step: str = "") -> Model:
        """By catalogue name, else by an id that exactly one entry has. With a
        config file anything else is refused; without one it is used as given."""
        wanted = model or self.steps.get(step) or self.default
        if wanted in self.models:
            return self.models[wanted]
        by_id = [m for m in self.models.values() if m.id == wanted]
        if len(by_id) == 1:
            return by_id[0]
        if len(by_id) > 1:
            raise ValueError(f"model id {wanted!r} is in the catalogue under several "
                             f"names ({', '.join(m.name for m in by_id)}); use the name")
        if self.from_file:
            raise ValueError(f"model {wanted!r} is not in the catalogue in {CONFIG_PATH}")
        return Model(name=wanted, provider="openrouter", id=wanted)


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default) not in ("0", "false", "False")


DEFAULT_HOSTS = "AtlasCloud,SiliconFlow"     # fp8 hosts of DeepSeek V3.2 with strict JSON, tried in this order


def _from_env() -> LLMConfig:
    openrouter = Provider(
        name="openrouter", base_url=OPENROUTER_BASE_URL, api_key_env="OPENROUTER_API_KEY",
        timeout=180, parallel=int(os.getenv("LLM_MAX_CONCURRENCY", "8")),
        headers={"HTTP-Referer": "http://localhost:3000",
                 "X-Title": "Saudi Banking Compliance Copilot"},
        request_extra={"usage": {"include": True}})
    default = Model(
        name=DEFAULT_MODEL, provider="openrouter", id=DEFAULT_MODEL,
        # hosts in order, comma-separated; SiliconFlow second since 2026-11-18 (OI-44: AtlasCloud at 73% uptime)
        pin={"provider": {"order": [p.strip() for p in os.getenv("LLM_PROVIDER", DEFAULT_HOSTS).split(",") if p.strip()],
                          "allow_fallbacks": _flag("LLM_ALLOW_FALLBACKS", "0"),
                          "quantizations": [os.getenv("LLM_QUANTIZATION", "fp8")]}})
    return LLMConfig(providers={"openrouter": openrouter}, models={DEFAULT_MODEL: default},
                     steps={}, from_file=False)


def _unknown(where: str, entry: dict, allowed: set) -> None:
    extra = set(entry) - allowed
    if extra:
        raise ValueError(f"{where}: unknown setting(s) {sorted(extra)}")


def _from_file(path: str) -> LLMConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    where = os.path.basename(path)

    providers = {}
    for name, p in (raw.get("providers") or {}).items():
        _unknown(f"{where} providers.{name}", p, _PROVIDER_KEYS)
        if not p.get("base_url"):
            raise ValueError(f"{where} providers.{name}: base_url is required")
        providers[name] = Provider(name=name, **p)
    if not providers:
        raise ValueError(f"{where}: no providers")

    models, seen = {}, set()
    for name, m in (raw.get("models") or {}).items():
        _unknown(f"{where} models.{name}", m, _MODEL_KEYS)
        if m.get("provider") not in providers:
            raise ValueError(f"{where} models.{name}: unknown provider {m.get('provider')!r}")
        mid = m.get("id") or ""
        if not mid or mid.startswith("~") or mid.endswith(":latest"):
            raise ValueError(f"{where} models.{name}: id must be a pinned version, got {mid!r}")
        if (m["provider"], mid) in seen:
            raise ValueError(f"{where} models.{name}: {mid!r} is listed twice for {m['provider']}")
        seen.add((m["provider"], mid))
        models[name] = Model(name=name, **m)

    steps = raw.get("steps") or {}
    if "default" not in steps:
        raise ValueError(f"{where}: steps.default is required")
    for step, name in steps.items():
        if name not in models:
            raise ValueError(f"{where} steps.{step}: {name!r} is not in models")

    options = {}
    for role, entries in (raw.get("options") or {}).items():
        if role not in OPTION_ROLES:
            raise ValueError(f"{where} options.{role}: unknown role (use {', '.join(OPTION_ROLES)})")
        out = []
        for i, o in enumerate(entries or []):
            _unknown(f"{where} options.{role}[{i}]", o, _OPTION_KEYS)
            if o.get("model") not in models:
                raise ValueError(f"{where} options.{role}[{i}]: {o.get('model')!r} is not in models")
            if not o.get("label"):
                raise ValueError(f"{where} options.{role}[{i}]: label is required")
            out.append(Option(**o, family=family(models[o["model"]])))
        if sum(o.default for o in out) != 1:
            raise ValueError(f"{where} options.{role}: exactly one entry must be the default")
        options[role] = out
    if options and set(options) != set(OPTION_ROLES):
        raise ValueError(f"{where} options: list both {' and '.join(OPTION_ROLES)}")

    return LLMConfig(providers=providers, models=models, steps=dict(steps), from_file=True, options=options)


def family(model: Model) -> str:
    """A model's family: the maker in its id (deepseek, qwen, google, mistralai). The reviewer must differ."""
    return model.id.split("/")[0].casefold()


_config: Optional[LLMConfig] = None
_lock = threading.Lock()


def get_config() -> LLMConfig:
    global _config
    with _lock:
        if _config is None:
            _config = _from_file(CONFIG_PATH) if os.path.exists(CONFIG_PATH) else _from_env()
        return _config


def reset() -> None:
    """Forget the loaded config, so the next client reads CONFIG_PATH again."""
    global _config
    with _lock:
        _config = None

"""
Shared LLM client for any OpenAI-compatible provider (OpenRouter, vLLM, Ollama,
LM Studio).

`staged_LLM_Analyzer.py`, `requirement_matcher.py` and `gap_analyzer.py` each
grew their own `_call_llm`. Only one of the three had retry, truncation
detection, a concurrency bound or determinism settings -- so the other two were
exposed to exactly the failure modes that were fixed in the analyzer:

  * no retry            -> one 429 loses the whole document
  * no finish_reason    -> a truncated reply is parsed as if it were complete
  * no concurrency cap  -> parallel callers stampede into rate limits
  * no provider pinning -> calls land on different engines and quantizations
  * env assumed loaded  -> matcher/gap_analyzer only work when imported after
                           pipeline_api has already called load_dotenv()

This module is the single place all of that lives.

Usage
-----
    from processor.llm_client import LLMClient, TruncatedResponseError

    client = LLMClient(step="req-extract")
    text = client.complete(prompt, max_tokens=800, expect_json=True)
    result = client.complete_result(prompt)     # text plus the call's record

Configuration
-------------
Providers, the model catalogue and a model per step come from config/llm.yml
(see processor/llm_config.py and config/llm.example.yml). Without that file the
client talks to OpenRouter as before, configured from the environment:
    OPENROUTER_API_KEY     required
    LLM_MAX_CONCURRENCY    default 8    total in-flight calls, process-wide
    LLM_PROVIDER           default AtlasCloud,SiliconFlow   hosts tried in this order (comma-separated)
    LLM_QUANTIZATION       default fp8
    LLM_ALLOW_FALLBACKS    default 0    0 = fail loudly rather than silently reroute
    LLM_MODEL              default deepseek/deepseek-v3.2

Either way, for every provider:
    LLM_DETERMINISTIC      default 1    temperature 0, top_p 1, seed, the model's pin
    LLM_SEED               default 20250101

See docs/determinism.md for why pinning matters and, more importantly, what it
does not fix.
"""

import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from typing import Optional

import requests
import truststore

from processor import llm_config
from processor.llm_config import DEFAULT_MODEL  # noqa: F401  (re-exported)

logger = logging.getLogger(__name__)

# Verify certificates against the OS trust store, as UC-2's orchestrator does for
# the whole process; certifi alone fails behind TLS-inspecting proxies.
truststore.inject_into_ssl()

_DETERMINISTIC = os.getenv("LLM_DETERMINISTIC", "1") not in ("0", "false", "False")
_SEED          = int(os.getenv("LLM_SEED", "20250101"))

# Transient conditions worth another attempt.
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)

DEFAULT_SYSTEM_PROMPT = (
    "You are a senior banking compliance officer specialising in SAMA and CMA regulations. "
    "Return only valid JSON unless explicitly told otherwise. Never hallucinate. "
    "Always respond in the same language as the source document."
)


class TruncatedResponseError(RuntimeError):
    """The model hit max_tokens; the payload is incomplete and must not be parsed.
    `result` is the call's LLMResult: the tokens were still spent."""
    result = None


class RunStopped(RuntimeError):
    """Raised by a before_call hook to stop the whole run before the next model call: cancelled, paused, over a cost
    cap, or a hosted model refused for a client document (the API service). Treated like StructuralLLMError: the
    analyzers re-raise it rather than recording one failed chunk. Nothing is sent for the call it stops."""


class StructuralLLMError(RuntimeError):
    """Every one of `attempts` retries failed with the same auth/connectivity-
    class error -- not a one-off. A bad API key or an unreachable endpoint
    will fail every subsequent call identically, so a caller processing many
    chunks/batches should stop rather than spend the rest of the run on calls
    equally certain to fail. Distinct from every other failure this client
    raises, which stays a per-call problem a caller can reasonably treat as
    "this one chunk had an issue" -- see requirement_analyzer.py and
    activity_analyzer.py, which re-raise this specifically rather than
    swallowing it like every other exception."""


class UnreadableReply(ValueError):
    """The reply arrived but isn't the JSON the step asked for."""


def _is_structural(exc: Exception) -> bool:
    """Bad credentials or an unreachable endpoint -- conditions where retrying
    the SAME call again is certain to fail again, unlike a rate limit or a
    transient 5xx (both already in RETRY_STATUS and retried before this is
    ever consulted)."""
    if isinstance(exc, requests.exceptions.ConnectionError):
        return True
    if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
        return exc.response.status_code in (401, 403)
    return False


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class LLMResult:
    """One call's reply and its record."""
    text: str
    model: str                  # catalogue name
    model_id: str               # as the provider reported it
    provider: str               # catalogue provider name
    upstream: Optional[str]     # who actually served it (OpenRouter reports this)
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    cached_tokens: Optional[int]
    cost: Optional[float]
    seconds: float              # whole call, retry back-off included
    attempts: int
    finish_reason: Optional[str]
    input_sha256: str           # the full request body
    output_sha256: str          # the reply as received, before <think> is stripped

    def as_dict(self) -> dict:
        return asdict(self)


class LLMClient:
    """One provider caller with retry, truncation detection and the provider's
    concurrency bound. Stateless apart from configuration -- safe to share
    across threads. The model is resolved once, here, and refused when a config
    file exists and does not list it."""

    def __init__(
        self,
        model: Optional[str] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        deterministic: Optional[bool] = None,
        seed: Optional[int] = None,
        referer: Optional[str] = None,
        title: Optional[str] = None,
        timeout: Optional[int] = None,
        step: str = "",
    ):
        config = llm_config.get_config()
        self.entry = config.resolve(model, step)
        self.provider = config.providers[self.entry.provider]
        self.model = self.entry.id
        self.system_prompt = system_prompt
        self.deterministic = _DETERMINISTIC if deterministic is None else deterministic
        self.seed = _SEED if seed is None else seed
        self.timeout = timeout or self.provider.timeout
        # Explicit values replace the provider's own headers of the same name;
        # a provider without them (a local server) gets neither.
        self.headers = {"Content-Type": "application/json", **self.provider.headers}
        if referer and "HTTP-Referer" in self.headers:
            self.headers["HTTP-Referer"] = referer
        if title and "X-Title" in self.headers:
            self.headers["X-Title"] = title
        if self.provider.api_key_env:
            api_key = os.getenv(self.provider.api_key_env)
            if not api_key:
                raise ValueError(f"Missing {self.provider.api_key_env} environment variable")
            self.headers["Authorization"] = f"Bearer {api_key}"
        # Called with one dict per response -- see complete_result(). Set by
        # whoever owns a database; this module stays DB-free.
        self.on_usage = None
        # Called with this client before every call, before anything is sent; may raise RunStopped (the API
        # service: cancel, pause, cost caps, client documents on local models only).
        self.before_call = None

    # ------------------------------------------------------------------ #

    def _build_payload(self, prompt: str, temperature: float, max_tokens: int,
                       expect_json: bool) -> dict:
        payload = {
            "model": self.model,
            # Sampling above 0 is itself a source of run-to-run variance.
            "temperature": 0 if self.deterministic else temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        if expect_json and self.entry.json_mode:
            payload["response_format"] = {"type": "json_object"}
        payload.update(self.provider.request_extra)
        payload.update(self.entry.request_extra)
        if self.deterministic:
            payload["top_p"] = 1
            payload["seed"] = self.seed
            # The pin (e.g. AtlasCloud, fp8) belongs to one model: another is
            # usually not served there and would fail with "no endpoints found".
            if self.entry.pin:
                payload.update(self.entry.pin)
        return payload

    def complete(
        self,
        prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 8000,
        expect_json: bool = False,
        attempts: int = 3,
        label: str = "",
    ) -> str:
        """Return the model's text. Raises TruncatedResponseError if the reply
        hit max_tokens, so callers can shard and retry rather than parse a
        half-written payload."""
        return self.complete_result(prompt, temperature, max_tokens, expect_json,
                                    attempts, label).text

    def complete_result(
        self,
        prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 8000,
        expect_json: bool = False,
        attempts: int = 3,
        label: str = "",
    ) -> LLMResult:
        """complete(), returning the text with the call's record."""
        if self.before_call:
            self.before_call(self)
        payload = self._build_payload(prompt, temperature, max_tokens, expect_json)
        input_sha256 = _sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False))
        name = self.provider.name
        tag = f"[{label}] " if label else ""
        last_exc = None
        started = time.monotonic()

        for attempt in range(attempts):
            if attempt:
                time.sleep(min(2 ** attempt, 8))
            try:
                with self.provider.semaphore:
                    resp = requests.post(self.provider.endpoint, headers=self.headers,
                                         json=payload, timeout=self.timeout)

                if resp.status_code in RETRY_STATUS:
                    last_exc = RuntimeError(
                        f"{name} HTTP {resp.status_code}: {resp.text[:200]}")
                    logger.warning(f"{tag}{last_exc} (attempt {attempt + 1}/{attempts})")
                    continue
                resp.raise_for_status()

                body = resp.json()
                choice = (body.get("choices") or [{}])[0]
                raw = (choice.get("message") or {}).get("content") or ""
                text = raw.strip()
                if self.entry.strip_think:
                    text = _THINK_RE.sub("", text)

                usage = body.get("usage") or {}
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                result = LLMResult(
                    text=text, model=self.entry.name, model_id=body.get("model") or self.model,
                    provider=name, upstream=body.get("provider"),
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                    cached_tokens=cached, cost=usage.get("cost"),
                    seconds=round(time.monotonic() - started, 3), attempts=attempt + 1,
                    finish_reason=choice.get("finish_reason"),
                    input_sha256=input_sha256, output_sha256=_sha256(raw))

                if usage:
                    logger.info(
                        f"{tag}tokens in={usage.get('prompt_tokens')} "
                        f"out={usage.get('completion_tokens')}"
                        + (f" cached={cached}" if cached else "")
                        + f" provider={body.get('provider')}")
                if self.on_usage:
                    try:
                        self.on_usage({
                            "model": result.model_id,
                            "provider": result.upstream,
                            "prompt_tokens": result.prompt_tokens,
                            "completion_tokens": result.completion_tokens,
                            "cached_tokens": cached,
                            "cost": result.cost,
                            "model_name": result.model,
                            "provider_name": result.provider,
                            "seconds": result.seconds,
                            "attempts": result.attempts,
                            "finish_reason": result.finish_reason,
                            "input_sha256": result.input_sha256,
                            "output_sha256": result.output_sha256})
                    except Exception as e:
                        logger.warning(f"{tag}usage callback failed: {e}")

                if result.finish_reason == "length":
                    err = TruncatedResponseError(
                        f"{tag}hit max_tokens={max_tokens}; response incomplete")
                    err.result = result
                    raise err

                return result

            except TruncatedResponseError:
                raise
            except requests.exceptions.RequestException as e:
                last_exc = e
                logger.warning(f"{tag}{name} request error: {e} "
                               f"(attempt {attempt + 1}/{attempts})")

        logger.error(f"{tag}{name} failed after {attempts} attempts: {last_exc}")
        if last_exc is not None and _is_structural(last_exc):
            raise StructuralLLMError(
                f"{tag}every attempt failed the same way (likely a bad API key or "
                f"unreachable endpoint), not a transient error: {last_exc}"
            ) from last_exc
        err = last_exc if last_exc else RuntimeError(f"{name} call failed")
        err.attempts = attempts
        raise err


class StepClients:
    """One client per analysis step, and the record of every call they make.

    `model` is one model for every step, or {step: model} overrides where
    "default" fills only steps the config doesn't name."""

    def __init__(self, steps, model=None, on_usage=None, **client_kwargs):
        overrides = {s: model for s in steps} if isinstance(model, str) else dict(model or {})
        configured = llm_config.get_config().steps
        self.clients = {}
        for step in steps:
            chosen = overrides.get(step) or (None if step in configured
                                             else overrides.get("default"))
            client = LLMClient(model=chosen, step=step, **client_kwargs)
            client.on_usage = on_usage
            self.clients[step] = client
        self._calls = []
        self._lock = threading.Lock()

    @property
    def on_usage(self):
        return next(iter(self.clients.values())).on_usage

    @on_usage.setter
    def on_usage(self, callback) -> None:
        for client in self.clients.values():
            client.on_usage = callback

    @property
    def before_call(self):
        return next(iter(self.clients.values())).before_call

    @before_call.setter
    def before_call(self, callback) -> None:
        for client in self.clients.values():
            client.before_call = callback

    def reset(self) -> None:
        with self._lock:
            self._calls = []

    def complete(self, step: str, prompt: str, **kwargs) -> str:
        try:
            result = self.clients[step].complete_result(prompt, label=step, **kwargs)
        except TruncatedResponseError as e:
            if e.result is not None:
                self._add(step, e.result)
            raise
        self._add(step, result)
        return result.text

    def _add(self, step: str, result: LLMResult) -> None:
        call = {"step": step, **result.as_dict()}
        del call["text"]
        with self._lock:
            self._calls.append(call)

    def summary(self) -> dict:
        """The models used per step, every call made since reset(), and totals
        per step and overall."""
        with self._lock:
            calls = list(self._calls)
        usage = {}
        for c in calls:
            for key in (c["step"], "total"):
                u = usage.setdefault(key, {"calls": 0, "prompt_tokens": 0,
                                           "completion_tokens": 0, "cost": 0.0, "seconds": 0.0})
                u["calls"] += 1
                u["prompt_tokens"] += c["prompt_tokens"] or 0
                u["completion_tokens"] += c["completion_tokens"] or 0
                u["cost"] += c["cost"] or 0.0
                u["seconds"] += c["seconds"]
        return {"models": {s: c.entry.name for s, c in self.clients.items()},
                "llm_calls": calls, "usage": usage}

"""The API service's settings: the `api:` section of config/uc15.yml, over these defaults."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS = {
    "data_dir": "api_data",                 # the job file (jobs.sqlite3) and the audit log (audit.jsonl)
    "keys_file": "config/api_keys.yml",     # hashed API keys; never committed (like .env)
    "max_jobs": 2,                          # analyses running at once; the rest wait in the queue
    "max_documents": 50,                    # per request, documents and previous_documents together
    "max_text_chars": 5_000_000,            # per request, all text, html and sections together
    "max_file_bytes": 25 * 1024 * 1024,     # per document file, after base64 decoding
    "max_body_bytes": 80 * 1024 * 1024,     # per request, from Content-Length
    "max_findings": 500,                    # per feedback request (the library's own limit)
    "cost_cap_per_job_usd": 2.0,            # a job stops before the call that would start past this
    "daily_cap_per_key_usd": 10.0,          # per key per UTC day, all its jobs together
    "requests_per_minute": 60,              # per key
    "result_days": 7,                       # a finished result is deleted after this many days ...
    "collected_grace_minutes": 60,          # ... or this long after it was first collected
    # a `gateway` key's request names the signed-in person in these headers (UC-108's names)
    "user_header": "X-User",
    "department_header": "X-Department",
    "roles_header": "X-Roles",              # comma-separated
    "analysis_roles": [],                   # X-Roles values that may start, read and cancel analyses; none by default
}


def load(overrides: dict = None) -> dict:
    """DEFAULTS, then config/uc15.yml's `api:` section, then `overrides` (tests). Unknown names are refused."""
    import uc15
    raw = dict(uc15._config().get("api") or {})
    raw.update(overrides or {})
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"uc15.yml api: unknown setting(s) {sorted(unknown)}")
    out = dict(DEFAULTS, **raw)
    for name, default in DEFAULTS.items():
        if isinstance(default, (int, float)) and not isinstance(default, bool):
            if not isinstance(out[name], (int, float)) or isinstance(out[name], bool) or out[name] <= 0:
                raise ValueError(f"uc15.yml api.{name} must be a positive number, got {out[name]!r}")
    for name in ("user_header", "department_header", "roles_header"):
        if not (isinstance(out[name], str) and out[name].strip()):
            raise ValueError(f"uc15.yml api.{name} must be a header name, got {out[name]!r}")
    roles = out["analysis_roles"]
    if not (isinstance(roles, list) and all(isinstance(r, str) and r.strip() for r in roles)):
        raise ValueError(f"uc15.yml api.analysis_roles must be a list of role names, got {roles!r}")
    out["analysis_roles"] = [r.strip() for r in roles]
    for name in ("data_dir", "keys_file"):
        if not os.path.isabs(out[name]):
            out[name] = os.path.join(ROOT, out[name])
    return out

"""UC-15's starting point (CHG-006).

Storage is off unless config/uc15.yml sets `storage: {enabled: true}`. On: every LLM
call is recorded, and analyze() saves requirements and activities, versioned, in
UC-15's own SQL Server database (UC15_DB or MSSQL_* in .env; storage/migrate.py makes
it). Off: nothing is read or stored, and no database or ODBC driver is needed.
Models always come from config/llm.yml.

    import uc15
    result = uc15.analyze([{"source_document": "main_body", "text": text}],
                          regulation_id=..., version_id=..., document_title=...)

Only the regulation text is required (CHG-007). Requirement types come from the
RequirementType table (storage on) or from config/uc15.yml's requirement_types,
else DEFAULT_REQUIREMENT_TYPES (storage off). A caller may still pass a list, but
only of names from that list: a name the table doesn't have would be saved with no
type (OI-27). The model and the regulation details were already optional.

analyze_requirements() and design_activities() run one layer each and save nothing;
see processor/analysis.py.
"""
import functools
import os

import yaml

from processor import analysis

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "uc15.yml")

# A copy of UC-2's RequirementType table (read over the VPN on 2026-11-20, 14 rows, in id order), used when
# storage is off and config/uc15.yml has no requirement_types (OI-28). The table stays the one list.
DEFAULT_REQUIREMENT_TYPES = [
    "Reporting", "Quantitative", "Event-Driven", "Principle", "Qualitative", "Approval", "Data Retention",
    "Implementation", "Policy and Procedure", "Review", "Training", "Assessment", "Framework", "Monitoring"]


def _config() -> dict:
    """config/uc15.yml, checked; {} when the file is absent."""
    if not os.path.exists(CONFIG_PATH):
        return {}
    with open(CONFIG_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    where = os.path.basename(CONFIG_PATH)
    known = {"storage", "reader", "requirement_types", "api"}   # reader: processor/reader_settings.py; api: api/settings.py
    if set(raw) - known:
        raise ValueError(f"{where}: unknown setting(s) {sorted(set(raw) - known)}")
    return raw


def storage_enabled() -> bool:
    """config/uc15.yml's storage.enabled; False when the file or the setting is absent (2026-11-22: a fresh
    checkout never writes to a database by accident; turn it on deliberately)."""
    where = os.path.basename(CONFIG_PATH)
    storage = _config().get("storage") or {}
    if set(storage) - {"enabled"}:
        raise ValueError(f"{where} storage: unknown setting(s) {sorted(set(storage) - {'enabled'})}")
    enabled = storage.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"{where} storage.enabled must be true or false, got {enabled!r}")
    return enabled


def configured_requirement_types() -> list:
    """The storage-off list: config/uc15.yml's requirement_types, else DEFAULT_REQUIREMENT_TYPES."""
    types = _config().get("requirement_types")
    if types is None:
        return list(DEFAULT_REQUIREMENT_TYPES)
    if not (isinstance(types, list) and types and all(isinstance(t, str) and t.strip() for t in types)):
        raise ValueError(f"{os.path.basename(CONFIG_PATH)} requirement_types must be a non-empty list of names")
    return [t.strip() for t in types]


def open_storage():
    """The storage layer, or None when storage is off."""
    if not storage_enabled():
        return None
    from storage.mssql_storage import MSSQLStorage   # only loaded when storage is on
    return MSSQLStorage.from_env()


def requirement_types(requested=None, storage=None) -> list:
    """The types a run uses (CHG-007): the stored list (storage on) or the configured one (off). A caller's own
    list may only hold names from it (OI-28: the table stays the one list; OI-27: an unknown name would be saved
    with no type)."""
    known = storage.requirement_types() if storage else configured_requirement_types()
    if requested is None:
        return known
    requested = list(requested)
    unknown = [t for t in requested if t not in known]
    if not requested or unknown:
        raise ValueError(f"requirement_types: {('unknown ' + repr(unknown)) if unknown else 'empty'}; "
                         f"leave it out to use the {'RequirementType table' if storage else 'configured list'} "
                         f"({len(known)} types)")
    return requested


def _with_storage(fn):
    @functools.wraps(fn)
    def run(*args, **kwargs):
        return fn(*args, storage=open_storage(), **kwargs)
    return run


def _with_storage_and_types(fn):
    @functools.wraps(fn)
    def run(documents, requirement_types_=None, **kwargs):
        storage = open_storage()
        types = requirement_types(kwargs.pop("requirement_types", requirement_types_), storage)
        return fn(documents, types, storage=storage, **kwargs)
    return run


def record_feedback(findings, *, result: dict, client: str, person: str, regulation_id: int = None) -> dict:
    """A client's findings (processor/feedback.py, CHG-028) applied to a result UC-15 returned: returns a corrected
    copy with a "feedback" block (applied, rejected). The same checks as analyze(feedback=...). No model is called.
    Storage on (CHG-030, a prototype): the valid findings are also stored, as received, for `regulation_id`
    ("saved": True, "stored_ids"), and reapplied to this client's results on every later run; they change the shared
    register only once a reviewer accepts them as general (review_feedback). The client and person are the caller's
    to supply; a future API takes them from its login, never from the request body."""
    from processor import feedback
    storage = open_storage()
    types = requirement_types(None, storage)
    out = feedback.apply(result, findings, client=client, person=person, requirement_types=types)
    if storage is not None:
        if regulation_id is None:
            raise ValueError("regulation_id is needed to store feedback with storage on")
        storage.ready()
        valid, _ = feedback.validate(findings, types)
        out["feedback"].update(saved=True, client=feedback.client_key(client),
                               stored_ids=storage.store_feedback(regulation_id, client, person, valid))
    return out


def review_feedback(feedback_id: int, decision: str, reviewer: str, scope: str = "client") -> bool:
    """A reviewer's decision on a stored finding (CHG-030, a prototype): decision "accepted" or "rejected"; scope
    "client" (that client's results only) or "general" (the shared register, from the next run). Storage on only.
    Returns False if no such finding."""
    storage = open_storage()
    if storage is None:
        raise ValueError("review_feedback needs storage on: findings are only stored then")
    storage.ready()
    return storage.review_feedback(feedback_id, decision, reviewer, scope)


analyze = _with_storage_and_types(analysis.analyze)
analyze_requirements = _with_storage_and_types(analysis.analyze_requirements)
design_activities = _with_storage(analysis.design_activities)

"""UC-15's analysis core (CHG-006): takes regulation text, returns requirements and
activities. It never touches a database; any reading or saving goes through the
storage object it is given, or doesn't happen when it gets none.

Two layers, each callable on its own:
    analyze_requirements   extract, classify, duplicate check
    design_activities      an activity decision for each requirement
analyze() runs both and is the only one that saves: a requirement is never stored
without its activity decision (CHG-016).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Protocol

from processor import failures, progress, prompts
from processor import feedback as fb
from processor.activity_analyzer import ActivityAnalyzer
from processor.requirement_analyzer import RequirementAnalyzer


class Storage(Protocol):
    """What the core needs from a storage layer (storage/mssql_storage.py). Optional too: ready() (raises if the
    database isn't set up; called before any AI call) and report() (a dict for result["storage"]) (CHG-035)."""

    def saved_model(self) -> dict: ...

    def requirement_types(self) -> List[str]: ...

    def open_requirement_keys(self, regulation_id: int) -> set: ...

    def usage_recorder(self, step: str, regulation_id: Optional[int],
                       version_id: Optional[int]) -> Callable[[dict], None]: ...

    def save(self, regulation_id: int, version_id: int, requirements: List[dict],
             activities: List[dict], failed: Optional[List[dict]] = None,
             sentence_keys: Optional[dict] = None, selection: bool = False,
             flagged_sections: Optional[List[dict]] = None,
             sentences_without_requirement: Optional[List[dict]] = None) -> dict: ...


def _ready(storage: Optional[Storage]) -> None:
    """The storage's readiness check, before anything else (CHG-035): a run never changes structure itself."""
    if storage is not None and hasattr(storage, "ready"):
        storage.ready()


def _report(storage: Optional[Storage]):
    return storage.report() if storage is not None and hasattr(storage, "report") else None


def save_result(storage: Storage, regulation_id: int, version_id: int, result: dict,
                selection: bool = False) -> dict:
    """The save step for a result analyze() returned, e.g. to retry a save that failed: no model is called. Returns
    the save's counts, or {"saved": False, "error": ...} if it failed, in which case nothing of it was written
    (one transaction, CHG-035)."""
    try:
        return storage.save(regulation_id, version_id, result["requirements"], result["activities"],
                            failed=[f for f in result["failed"] if f.get("step") != "save"],
                            sentence_keys=result.get("sentence_keys"), selection=selection,
                            flagged_sections=result.get("flagged_sections"),
                            sentences_without_requirement=result.get("sentences_without_requirement"))
    except Exception as e:
        return {"saved": False, "complete": False, "error": f"{type(e).__name__}: {str(e)[:300]}",
                "rolled_back": True}


def _hook(analyzer, storage: Optional[Storage], step: str, regulation_id, version_id, hooks: Optional[dict]) -> None:
    """The storage's usage recorder and the caller's hooks (the API service): `on_usage` (after each call, with the
    usage record), `before_call` (before each call; may raise llm_client.RunStopped) and `on_progress` (step, done,
    total: processor/progress.py). `job_id` in the hooks (the API's job) is stamped on the storage's usage rows."""
    client = analyzer.client
    analyzer.on_progress = (hooks or {}).get("on_progress")
    job_id = (hooks or {}).get("job_id")
    recorders = ([storage.usage_recorder(step, regulation_id, version_id, **({"job_id": job_id} if job_id else {}))]
                 if storage else [])
    if hooks and hooks.get("on_usage"):
        recorders.append(hooks["on_usage"])
    if recorders:
        client.on_usage = recorders[0] if len(recorders) == 1 else (lambda u: [r(u) for r in recorders])
    if hooks and hooks.get("before_call"):
        client.before_call = hooks["before_call"]


# CHG-033 (the user, 2026-11-22: no change in UC-2): UC-15 works out for itself that it was sent part of a
# regulation. Under this share of what it already knows (the previous version's sentences, else the stored open
# requirements), the run is treated as a selection: nothing is retired and no legacy row is closed. A real new
# version deleting more than this share is flagged for a person instead of retired. selection= still overrides.
SELECTION_COVERAGE = 0.5
SELECTION_MIN_KNOWN = 5      # below this much known, no detection (too little to compare)


def _detect_selection(stage_a: dict, storage: Optional[Storage], regulation_id: Optional[int]) -> Optional[dict]:
    """{"detected", "coverage", "basis", "known"}, or None when there is nothing to compare with."""
    keys = stage_a.get("sentence_keys") or {}
    previous = set(keys.get("previous") or [])
    if len(previous) >= SELECTION_MIN_KNOWN:
        coverage = len(set(keys.get("text") or []) & previous) / len(previous)
        basis, known = "sentences of the previous version", len(previous)
    elif storage is not None and regulation_id is not None and hasattr(storage, "open_requirement_keys"):
        stored = storage.open_requirement_keys(regulation_id)
        if len(stored) < SELECTION_MIN_KNOWN:
            return None
        coverage = len(stage_a.get("requirements") or []) / len(stored)
        basis, known = "stored open requirements", len(stored)
    else:
        return None
    return {"detected": coverage < SELECTION_COVERAGE, "coverage": round(min(coverage, 1.0), 3), "basis": basis,
            "known": known}


def _model(model, storage: Optional[Storage]):
    """An explicit model first, then the saved one, then config (None)."""
    if model is not None:
        return model
    return storage.saved_model() if storage else None


def _types(requirement_types, storage: Optional[Storage]) -> List[str]:
    """The caller's list, else the storage's (CHG-007)."""
    if requirement_types is not None:
        return requirement_types
    if storage is None:
        raise ValueError("requirement_types is needed without storage; uc15.analyze supplies the configured list")
    return storage.requirement_types()


def analyze_requirements(documents: List[Dict[str, str]], requirement_types: Optional[List[str]] = None, *,
                         document_title: str = "", regulator: str = "", reference: str = "",
                         publication_date: str = "", model=None,
                         storage: Optional[Storage] = None, regulation_id: Optional[int] = None,
                         version_id: Optional[int] = None,
                         previous_documents: Optional[List[Dict[str, str]]] = None,
                         reanalyse: bool = False, hooks: Optional[dict] = None, review_labels: bool = True) -> dict:
    """The requirement layer. Returns RequirementAnalyzer.extract_and_classify's result,
    with "status" and "failed" (CHG-012). documents: [{"source_document": label, "text": text}];
    previous_documents: the version these replace, same shape (CHG-019). requirement_types: None reads the
    storage's list (CHG-007); without storage a list is needed (uc15.py supplies the configured one).
    Feedback loop 1 always runs: the gap check (CHG-027) and the reviewer (CHG-029)."""
    _ready(storage)
    requirement_types = _types(requirement_types, storage)
    examples = None                          # CHG-031: accepted general corrections shown to the model
    if storage is not None and regulation_id is not None and hasattr(storage, "example_corrections"):
        examples = fb.prompt_examples(storage.example_corrections(regulation_id))
    ra = RequirementAnalyzer(model=_model(model, storage), examples=examples, review_labels=review_labels)
    stored = None
    _hook(ra, storage, "requirements", regulation_id, version_id, hooks)
    if storage:
        if previous_documents is not None and regulation_id is not None:
            prefix = f"REQ-{regulation_id}-"
            stored = {k[len(prefix):] for k in storage.open_requirement_keys(regulation_id)
                      if k.startswith(prefix)}
            if hasattr(storage, "sentences_without_requirement"):     # OI-33: not a gap (element 5)
                stored |= set(storage.sentences_without_requirement(regulation_id))
    return ra.extract_and_classify(documents=documents, document_title=document_title,
                                   requirement_types=requirement_types, regulator=regulator,
                                   reference=reference, publication_date=publication_date,
                                   previous_documents=previous_documents, reanalyse=reanalyse,
                                   stored_keys=stored)


def design_activities(requirements: List[dict], chunk_texts: Dict[int, str], *, model=None,
                      storage: Optional[Storage] = None, regulation_id: Optional[int] = None,
                      version_id: Optional[int] = None, hooks: Optional[dict] = None) -> dict:
    """The activity layer. Returns {"activities": [...], "status", "failed"} plus the
    run's LLM record (models, llm_calls, usage)."""
    _ready(storage)
    aa = ActivityAnalyzer(model=_model(model, storage))
    _hook(aa, storage, "activities", regulation_id, version_id, hooks)
    activities = aa.design_activities(requirements=requirements, chunk_texts=chunk_texts)
    return {"activities": activities, "status": failures.status(aa.failed),
            "failed": list(aa.failed), "prompt_versions": {"activity-design": prompts.ACTIVITY,
                                                           "data-rule": prompts.DATA_RULE},
            **aa.llm.summary()}


def analyze(documents: List[Dict[str, str]], requirement_types: Optional[List[str]] = None, *,
            document_title: str = "", regulator: str = "", reference: str = "",
            publication_date: str = "", model=None, storage: Optional[Storage] = None,
            regulation_id: Optional[int] = None, version_id: Optional[int] = None,
            previous_documents: Optional[List[Dict[str, str]]] = None,
            reanalyse: bool = False, selection: bool = False,
            feedback: Optional[list] = None, client: str = "", person: str = "",
            hooks: Optional[dict] = None, review_labels: bool = True) -> dict:
    """Both layers, then the save when there is storage. Returns {"status", "failed"
    (both layers' failures, CHG-012), "requirements", "activities", "chunk_texts",
    "duplicate_check", "flagged_sections" (CHG-014), "sections" (CHG-019), "reading" (how each document was
    read and cleaned, CHG-022 / 025 / 011),
    "llm": {"requirements": record, "activities": record} (each with its prompt_versions, CHG-010),
    "save": the save step's counts, or None without storage}.
    With previous_documents, only new and changed sections are analysed (CHG-019).
    selection=True (OI-53): `documents` hold part of the regulation only (one article or section); the
    save then retires nothing, so the articles not sent stay open. Without it, UC-15 detects a part itself (CHG-033):
    under SELECTION_COVERAGE of the previous version's sentences, or of the stored open requirements, it is treated the
    same way, with a "partial_document" flag; result["selection"] says which.
    feedback (CHG-028): a client's findings on this regulation (processor/feedback.py), with the client and person
    who sent them. Requirement findings are applied before activity design, so a missed requirement gets its
    activity and a row marked not a requirement gets none; activity findings after it. The result's "feedback"
    block lists what was applied and what was rejected.
    With storage on (CHG-030, CHG-035 element 7; a prototype): new findings are stored (status received), never
    applied to the shared register. Corrections a reviewer accepted as general are applied before activity design
    and saved (result["feedback_general"]). The client's own stored and new findings are applied after the save, to
    the returned result only (result["feedback"], with not_applied for a requirement not in this run): a missed
    requirement added that way has no activity designed. `client` alone (no feedback=) applies the client's stored
    findings."""
    if storage and (regulation_id is None or version_id is None):
        raise ValueError("regulation_id and version_id are needed to save; "
                         "turn storage off to analyse without them")
    _ready(storage)
    requirement_types = _types(requirement_types, storage)
    checked = None
    if feedback is not None:                 # the call's own mistakes are raised before any model is paid
        fb.check_sender(client, person)
        checked = fb.validate(feedback, requirement_types)
    stored_ids, rejected_on_arrival = [], []
    if storage and checked is not None:      # stored as received; changes only this client's view (element 7)
        stored_ids = storage.store_feedback(regulation_id, client, person, checked[0])
        rejected_on_arrival = checked[1]
        checked = None
    general = storage.general_feedback(regulation_id) if storage and hasattr(storage, "general_feedback") else []
    model = _model(model, storage)   # read once: both layers use the model the run started with (D21)
    ids = {"storage": storage, "regulation_id": regulation_id, "version_id": version_id, "hooks": hooks}
    stage_a = analyze_requirements(documents, requirement_types, document_title=document_title,
                                   regulator=regulator, reference=reference,
                                   publication_date=publication_date, model=model,
                                   previous_documents=previous_documents, reanalyse=reanalyse,
                                   review_labels=review_labels, **ids)
    if checked is not None:
        stage_a = fb.apply(stage_a, feedback, client=client, person=person, requirement_types=requirement_types,
                           kinds=fb.REQUIREMENT_KINDS, _validated=checked)
    if general:                              # accepted as general: they reach the register (element 7)
        stage_a = fb.apply_stored(stage_a, general, requirement_types=requirement_types, block="feedback_general",
                                  kinds=fb.REQUIREMENT_KINDS)
    hidden = [r for r in stage_a["requirements"] if r.get("feedback_status") == fb.NOT_A_REQUIREMENT]
    hidden_ids = {id(r) for r in hidden}
    stage_b = design_activities([r for r in stage_a["requirements"] if id(r) not in hidden_ids],
                                stage_a["chunk_texts"], model=model, **ids)
    stage_b["activities"] += [fb.no_activity(r) for r in hidden]
    if checked is not None:
        stage_b = dict(stage_b, requirements=stage_a["requirements"], chunk_texts=stage_a["chunk_texts"],
                       feedback=stage_a["feedback"])
        stage_b = fb.apply(stage_b, feedback, client=client, person=person, requirement_types=requirement_types,
                           kinds=("wrong_activity",), _validated=(checked[0], []))
        stage_a = dict(stage_a, requirements=stage_b["requirements"], feedback=stage_b["feedback"])
    if general:
        stage_b = fb.apply_stored(dict(stage_b, requirements=stage_a["requirements"],
                                       chunk_texts=stage_a["chunk_texts"],
                                       feedback_general=stage_a["feedback_general"]),
                                  general, requirement_types=requirement_types, block="feedback_general",
                                  kinds=("wrong_activity",))
        stage_a = dict(stage_a, requirements=stage_b["requirements"], feedback_general=stage_b["feedback_general"])
    record = ("models", "llm_calls", "usage", "prompt_versions")
    failed = stage_a["failed"] + stage_b["failed"]
    detection = None if selection else _detect_selection(stage_a, storage, regulation_id)
    detected = bool(detection and detection["detected"])
    flagged = list(stage_a["flagged_sections"])
    if detected:
        flagged.append({"section": None, "reference": "", "document": "", "check": "partial_document",
                        "detail": f"the text holds {detection['coverage']:.0%} of the {detection['basis']} "
                                  f"({detection['known']}): treated as part of the regulation, nothing retired"})
    result = {
        **({"feedback": stage_a["feedback"]} if checked is not None else {}),
        **({"feedback_general": stage_a["feedback_general"]} if general else {}),
        "status": failures.status(failed),
        "failed": failed,
        "requirements": stage_a["requirements"],
        "activities": stage_b["activities"],
        "chunk_texts": stage_a["chunk_texts"],
        "duplicate_check": stage_a["duplicate_check"],
        "flagged_sections": flagged,
        "selection": {"explicit": selection, "detected": detected, "treated_as_selection": selection or detected,
                      **({k: detection[k] for k in ("coverage", "basis", "known")} if detection else {})},
        "sections": stage_a["sections"],
        "reading": stage_a.get("reading", []),
        "sentence_keys": stage_a["sentence_keys"],
        "sentences_without_requirement": stage_a.get("sentences_without_requirement", []),
        "gap_check": stage_a.get("gap_check"),
        "review": stage_a.get("review"),
        "prompt_examples": stage_a.get("prompt_examples", {}),
        "llm": {"requirements": {k: stage_a[k] for k in record},
                "activities": {k: stage_b[k] for k in record}},
        "save": None,
    }
    if storage:
        # A failed save writes nothing (one transaction) and loses nothing: the result is returned with the
        # failure, and save_result() retries the save without calling a model (CHG-035).
        on_progress = (hooks or {}).get("on_progress")
        progress.report(on_progress, "saving", 0, 1)
        result["save"] = save_result(storage, regulation_id, version_id, result, selection=selection or detected)
        progress.report(on_progress, "saving", 1, 1)
        if result["save"].get("saved") is False:
            result["failed"] = failed + [failures.entry("save", None, "", "", result["save"]["error"], 1)]
            result["status"] = failures.status(result["failed"])
        if client and hasattr(storage, "client_feedback"):     # the client's view, never saved (element 7)
            mine = storage.client_feedback(regulation_id, client)
            if mine:
                result = fb.apply_stored(result, mine, requirement_types=requirement_types, block="feedback")
            if mine or stored_ids or rejected_on_arrival:
                result.setdefault("feedback", {"applied": [], "not_applied": [], "rejected": []})
                result["feedback"].update(client=fb.client_key(client), stored_ids=stored_ids, saved=True)
                result["feedback"]["rejected"] = rejected_on_arrival + result["feedback"]["rejected"]
    result["storage"] = _report(storage)
    return result

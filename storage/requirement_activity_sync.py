"""
Requirement/Activity versioning -- diffs a fresh Stage A/B extraction against
what's already stored for a regulation, and writes only what actually
changed. Separate from requirement_analyzer.py/activity_analyzer.py on
purpose: those stay DB-free (same reasoning as every other analyzer here),
this is the one place that owns the write decision.

THE LOGIC, in one line: ref_key is derived from the regulation's own sentence
(requirement_ref_key below), so unchanged content re-hashes to the same ref_key
on every re-analysis, whichever model ran it. A row that already exists with that
ref_key needs no write at all; only genuinely new, vanished, or RESURRECTED
content produces one.

Requirement/Activity rows are permanent, content-addressed catalogs -- one
row per distinct ref_key, ever, never duplicated, never deleted. Version
lifecycle lives entirely in RequirementSpan/ActivitySpan
(migrations/2026-09-08_requirement_activity_spans.sql): a requirement/
activity can have MORE THAN ONE span, one per contiguous stretch of being
active, which is what lets content that was superseded reappear later
without hitting ref_key's UNIQUE constraint or misrepresenting the gap in
between as "always active" -- a single introduced/superseded pair on the
content row itself (the earlier design) could not represent that gap at all.

Three outcomes per ref_key, checked in this order:
    ref_key has an OPEN span already      -> unchanged, untouched
    ref_key exists but has no open span   -> RESURRECTED: reuse the same
                                              requirement_id/activity_id,
                                              open a new span, no content write
    ref_key has never been seen before    -> genuinely NEW: insert content
                                              row + its first span

    a previously-open ref_key missing from this run -> close its span
                                              (mark_*_superseded)

Activities are diffed the SAME way, but only ever for a requirement this run
actually touched (inserted or reactivated) -- an UNCHANGED requirement's
activities are left completely alone, on purpose. Re-running Stage B against
requirements the content diff says are identical is a separate, deliberate
operation (e.g. after a prompt improvement), not something a
content-triggered recrawl should do on its own.
"""

import hashlib
import logging
import re
from typing import Dict, List, Optional

from processor.requirement_ids import sentence_key

logger = logging.getLogger(__name__)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().casefold())


def legacy_requirement_ref_key(regulation_id: int, source_reference: str, text: str) -> str:
    """REQ-{regulation_id}-{sha256(source_reference + "|" + normalized_text)[:10]}:
    the model's wording, so it changes with the model. Used when no quote was found."""
    digest = hashlib.sha256(
        f"{(source_reference or '').strip()}|{_norm(text)}".encode("utf-8")).hexdigest()[:10]
    return f"REQ-{regulation_id}-{digest}"


def requirement_ref_key(regulation_id: int, r: dict) -> str:
    """Built from the regulation's own sentence (CHG-017) when the requirement's
    quote was found in its source (requirement_analyzer._anchor_quotes)."""
    if not r.get("quote_verified"):
        return legacy_requirement_ref_key(
            regulation_id, r.get("source_reference", ""), r.get("description", ""))
    return f"REQ-{regulation_id}-{sentence_key(r.get('source_document'), r['id_sentence'], r['id_occurrence'])}"


def compute_activity_ref_key(requirement_id: int, suggested_activity_type: str, text: str) -> str:
    """ACT-{requirement_id}-{sha256(suggested_activity_type + "|" + normalized_text)[:10]}"""
    digest = hashlib.sha256(
        f"{(suggested_activity_type or '').strip()}|{_norm(text)}".encode("utf-8")).hexdigest()[:10]
    return f"ACT-{requirement_id}-{digest}"


def _reasons(row: dict) -> List[str]:
    """A requirement's or activity's review reasons as the run left them (CHG-035 element 4)."""
    reasons = list(row.get("review_reasons") or [])
    if row.get("feedback_status"):                       # an accepted general correction (element 7)
        reasons.append(f"accepted client correction: {row['feedback_status']}")
    if row.get("needs_manual_review") and not reasons:
        reasons.append("needs manual review")
    return reasons


def _flag_detail(flag: dict) -> str:
    import json
    return json.dumps({k: v for k, v in flag.items() if k not in ("section", "reference", "document", "check")},
                      ensure_ascii=False, default=str)


def _sync_activities_for_requirement(
    repo,
    requirement_id: int,
    version_id: int,
    this_runs_activities: List[dict],
    counts: Dict[str, int],
) -> None:
    """The same unchanged/resurrected/new logic as the top-level requirement
    diff, one level down. Works unchanged whether requirement_id is brand
    new (both lookups below come back empty, so every wanted activity is
    "new") or reactivated (it may carry real history from an earlier span)
    -- no separate code path needed for either case, same as the caller
    doesn't need one either."""
    all_known = repo.get_all_activities_for_requirement(requirement_id)
    currently_active = repo.get_current_activities_for_requirement(requirement_id)
    seen_ref_keys = set()

    for act in this_runs_activities:
        if not act.get("activity_needed"):
            continue
        ref_key = compute_activity_ref_key(
            requirement_id, act.get("suggested_activity_type", ""), act.get("description", ""))
        if ref_key in seen_ref_keys:          # CHG-026 Fix 2 (OI-47): written once per save, never twice
            logger.warning(f"activity {ref_key} repeated for requirement {requirement_id}; written once")
            continue
        seen_ref_keys.add(ref_key)

        if ref_key in currently_active:
            _add_reasons(repo, "activity", currently_active[ref_key], _reasons(act), counts)
            continue  # unchanged, untouched

        if ref_key in all_known:
            repo.open_activity_span(all_known[ref_key], version_id)
            _add_reasons(repo, "activity", all_known[ref_key], _reasons(act), counts)
            counts["activities_reactivated"] += 1
            continue

        activity_id = repo.insert_activity(
            requirement_id=requirement_id, version_id=version_id, ref_key=ref_key,
            title=act.get("title", ""), description=act.get("description", ""),
            suggested_department=act.get("suggested_department", ""), frequency=act.get("frequency", ""),
            frequency_type=act.get("frequency_type"), priority=act.get("priority", ""),
            evidence_expected=act.get("evidence_expected") or [],
            suggested_activity_type=act.get("suggested_activity_type", ""),
        )
        _add_reasons(repo, "activity", activity_id, _reasons(act), counts)
        counts["activities_inserted"] += 1

    for ref_key, activity_id in currently_active.items():
        if ref_key not in seen_ref_keys:
            repo.mark_activity_superseded(activity_id, version_id)
            counts["activities_superseded"] += 1


def _add_reasons(repo, kind: str, row_id: int, reasons: List[str], counts: Dict[str, int]) -> None:
    """Merges a row's review reasons into the stored ones (never removes any); counted when the row changed."""
    if reasons and getattr(repo, f"add_{kind}_review_reasons")(row_id, reasons):
        counts["review_reasons_saved"] += 1


def _corrected(r: dict, kind: str) -> List[dict]:
    """The accepted general corrections of `kind` on this row (element 7; client-scoped ones never reach the save)."""
    return [f for f in r.get("feedback") or [] if f.get("kind") == kind]


def _carry_corrected_quote(repo, regulation_id: int, r: dict, ref_key: str, all_known: Dict[str, int],
                           current: Dict[str, int], counts: Dict[str, int]) -> None:
    """A corrected quote moves a requirement to a new sentence key: the stored row takes the new ref_key, keeping its
    id, history and activities (element 7)."""
    for f in _corrected(r, "bad_quote"):
        for c in f.get("changes") or []:
            if c.get("field") != "sentence_key" or not c.get("from"):
                continue
            old = f"REQ-{regulation_id}-{c['from']}"
            if old in all_known and ref_key not in all_known:
                requirement_id = all_known.pop(old)
                repo.update_requirement_ref_key(requirement_id, ref_key)
                all_known[ref_key] = requirement_id
                if old in current:
                    current[ref_key] = current.pop(old)
                counts["requirements_rekeyed"] += 1


def _label(x: dict) -> str:
    return " / ".join(v for v in (x.get("disposition"), x.get("requirement_type")) if v)


def _settle_labels(repo, requirement_id: int, r: dict, stored: Dict[int, dict], counts: Dict[str, int]) -> None:
    """CHG-034 (the user's OI-06 option B, built 2026-11-22): a stored requirement's label changes only when two runs
    in a row agree on the new one. A first different label is kept as pending, with a review reason; the same one
    again replaces the stored label; a run that goes back to the stored label clears the pending one. Rows corrected
    by an accepted correction are left to it (the correction is applied to every run first)."""
    import json
    old = stored.get(requirement_id)
    if old is None or not r.get("disposition"):
        return
    new = {"disposition": r.get("disposition") or "", "requirement_type": r.get("requirement_type") or ""}
    have = {"disposition": old.get("disposition") or "", "requirement_type": old.get("requirement_type") or ""}
    try:
        pending = json.loads(old["pending_labels"]) if old.get("pending_labels") else None
    except ValueError:
        pending = None
    if new == have:
        if pending:
            repo.set_pending_labels(requirement_id, None)
            counts["labels_pending_cleared"] += 1
        return
    if pending == new:
        repo.update_requirement_labels(requirement_id, new["disposition"], r.get("nature", ""),
                                       new["requirement_type"], r.get("disposition_reason", ""))
        repo.set_pending_labels(requirement_id, None)
        _add_reasons(repo, "requirement", requirement_id,
                     [f"label corrected: two runs agreed ({_label(have)} -> {_label(new)})"], counts)
        counts["labels_corrected"] += 1
        return
    repo.set_pending_labels(requirement_id, json.dumps(new, ensure_ascii=False))
    _add_reasons(repo, "requirement", requirement_id,
                 [f"a run labelled this {_label(new)}; the stored label is {_label(have)}; it changes if the next run "
                  f"agrees"], counts)
    counts["labels_pending"] += 1


def _apply_accepted_corrections(repo, requirement_id: int, version_id: int, r: dict, its_activities: List[dict],
                                counts: Dict[str, int]) -> None:
    """Accepted general corrections reach a stored, unchanged requirement (element 7): its labels, and its activities
    (none if marked not a requirement or not needed; frequency type and priority otherwise)."""
    if not r.get("feedback"):
        return
    if _corrected(r, "wrong_label"):
        repo.update_requirement_labels(requirement_id, r.get("disposition", ""), r.get("nature", ""),
                                       r.get("requirement_type", ""), r.get("disposition_reason", ""))
        counts["corrections_applied"] += 1
    if r.get("feedback_status") or _corrected(r, "wrong_activity"):
        current = repo.get_current_activities_for_requirement(requirement_id)
        needed = [a for a in its_activities if a.get("activity_needed")]
        if not needed:
            for activity_id in current.values():
                repo.mark_activity_superseded(activity_id, version_id)
                counts["activities_superseded"] += 1
        else:
            wanted = {compute_activity_ref_key(requirement_id, a.get("suggested_activity_type", ""),
                                               a.get("description", "")): a for a in needed}
            for ref, activity_id in current.items():
                if ref in wanted:
                    repo.update_activity_fields(activity_id, wanted[ref].get("frequency_type"),
                                                wanted[ref].get("priority"))
        counts["corrections_applied"] += 1


# OI-56 (the user, 2026-11-22: option 2): stored rows from UC-2's earlier pipeline have wording-based keys a new run
# can't rebuild. On a clean full run they are matched to this run's new requirements by wording, one to one, the most
# alike first; a match keeps the old row's id, activities and history (flagged for a person to check); the rest are
# closed, recorded as replaced by this version.
LEGACY_MATCH = 0.6            # statement similarity (difflib ratio on normalised text) needed for a match


def _match_legacy_rows(repo, regulation_id: int, requirements: List[dict], legacy: Dict[str, int],
                       all_known: Dict[str, int], current: Dict[str, int], counts: Dict[str, int]) -> List[dict]:
    """Matches stored rows that can't be placed (`legacy`: ref_key -> id) to the requirements this run would insert,
    by wording; each match takes the new ref_key in place. Returns the matches, for the result and review."""
    import difflib
    new = [(requirement_ref_key(regulation_id, r), r) for r in requirements]
    new = [(k, r) for k, r in new if k not in all_known
           and legacy_requirement_ref_key(regulation_id, r.get("source_reference", ""),
                                          r.get("description", "")) not in all_known]
    if not new or not legacy:
        return []
    texts = repo.get_requirement_descriptions(list(legacy.values()))
    pairs = []
    for old_key, requirement_id in legacy.items():
        old_text = _norm(texts.get(requirement_id, ""))
        for new_key, r in new:
            m = difflib.SequenceMatcher(None, old_text, _norm(r.get("description", "")))
            if m.real_quick_ratio() >= LEGACY_MATCH and m.quick_ratio() >= LEGACY_MATCH:
                score = m.ratio()
                if score >= LEGACY_MATCH:
                    pairs.append((score, old_key, requirement_id, new_key, r))
    matches, used_old, used_new = [], set(), set()
    for score, old_key, requirement_id, new_key, r in sorted(pairs, key=lambda p: -p[0]):
        if old_key in used_old or new_key in used_new:
            continue
        used_old.add(old_key)
        used_new.add(new_key)
        repo.update_requirement_ref_key(requirement_id, new_key)
        all_known.pop(old_key, None)
        all_known[new_key] = requirement_id
        current.pop(old_key, None)
        current[new_key] = requirement_id
        if hasattr(repo, "add_requirement_review_reasons") and repo.add_requirement_review_reasons(
                requirement_id, [f"carried over from an earlier analysis (wording {round(score * 100)}% alike); "
                                 f"check it still matches"]):
            counts["review_reasons_saved"] += 1
        counts["legacy_matched"] += 1
        matches.append({"requirement_id": requirement_id, "old_ref_key": old_key, "new_ref_key": new_key,
                        "similarity": round(score, 2), "old": texts.get(requirement_id, "")[:200],
                        "new": r.get("description", "")[:200]})
    return matches


def _convert_legacy_key(repo, regulation_id: int, r: dict, ref_key: str,
                        all_known: Dict[str, int], current: Dict[str, int],
                        counts: Dict[str, int]) -> None:
    """CHG-017's one-time conversion: a stored row still under its legacy key
    for this requirement takes the new key in place, keeping its history. Only
    matches if the model words the requirement as the stored run did."""
    legacy = legacy_requirement_ref_key(
        regulation_id, r.get("source_reference", ""), r.get("description", ""))
    if legacy not in all_known:
        return
    requirement_id = all_known.pop(legacy)
    repo.update_requirement_ref_key(requirement_id, ref_key)
    all_known[ref_key] = requirement_id
    if legacy in current:
        current[ref_key] = current.pop(legacy)
    counts["requirements_rekeyed"] += 1


def _why_incomplete(requirement: dict, its_activities: List[dict]) -> str:
    """Why this requirement can't be saved yet, or "" (CHG-016)."""
    if requirement.get("classification_failed"):
        return "classification failed"
    if not its_activities:
        return "no activity decision"
    if any(a.get("design_failed") for a in its_activities):
        return "activity design failed"
    return ""


def sync_requirements_and_activities(
    repo,
    regulation_id: int,
    version_id: int,
    requirements: List[dict],
    activities: List[dict],
    failed: Optional[List[dict]] = None,
    sentence_keys: Optional[dict] = None,
    selection: bool = False,
    flagged_sections: Optional[List[dict]] = None,
    sentences_without_requirement: Optional[List[dict]] = None,
) -> Dict[str, object]:
    """Writes the diff between `requirements`/`activities` (this run's Stage
    A/B output, keyed by requirement_local_id -- see requirement_analyzer.py/
    activity_analyzer.py) and what's currently active for `regulation_id`.

    Returns counts: {"requirements_inserted", "requirements_reactivated",
    "requirements_superseded", "requirements_unchanged",
    "activities_inserted", "activities_reactivated", "activities_superseded",
    "requirements_held_back", "requirements_rekeyed"}, plus "complete" and
    "held_back": a new or returning requirement whose classification or activity
    design failed is not saved and not retired, so the next run redoes it.
    "requirements_rekeyed" counts stored rows moved to the new ref_key scheme.

    failed: the run's failed[] (CHG-012). If any extraction failed, nothing is retired
    this run ("retirement_skipped"; "requirements_not_retired" counts what would have
    been): stored rows can't be matched to a failed section, so retiring waits for a
    clean run. New and returning requirements are still written.

    sentence_keys (CHG-019, from the analysis): a stored requirement this run didn't
    produce is retired only if its sentence was in the previous version and is gone from
    this one. Otherwise it stays open: carried over from a section not re-analysed
    ("requirements_carried"), its sentence still in the text ("kept", flagged for
    review), or placed in neither text, e.g. an older wording-based key ("unplaced").
    Without sentence_keys, every one is retired, as before.

    selection (OI-53): the run had part of the regulation only (one article or section). Nothing
    is retired: a stored requirement this run didn't produce is counted in
    "requirements_outside_selection" and stays open, since the save step can't tell an article
    that wasn't sent from one that was deleted. One whose sentence is in the selection's text
    is still "kept" for review. Retiring waits for a run of the whole regulation.

    Review flags (CHG-035 element 4): every requirement and activity this run saves or finds unchanged gets its
    review reasons merged into its stored ones (a possible duplicate names the other's ref_key; a requirement kept
    open because its sentence is still in the text says so); none is ever removed. flagged_sections (the analysis's
    section checks) are raised in RegulationReviewFlag, one open flag per section and check.
    "review_reasons_saved" counts rows whose reasons changed; "section_flags_raised" / "section_flags_already_open".

    Legacy rows (OI-56): on a clean full run (no extraction failure, not a selection, no section skipped) stored rows
    that can't be placed in either version's text are matched to this run's new requirements by wording, one to one
    ("legacy_matched", "legacy_matches"): a match keeps its id, activities and history and is flagged for review. The
    rest are closed as replaced by this version ("legacy_closed"). On any other run they stay open ("unplaced").
    Rows in sections this run didn't analyse are untouched.

    sentences_without_requirement (OI-33, element 5): 'shall/must' sentences the run judged to give no requirement
    are recorded, once per regulation, so an unchanged section holding one isn't re-analysed every run.
    "sentences_recorded" counts new ones.
    """
    counts = {
        "requirements_inserted": 0, "requirements_reactivated": 0,
        "requirements_superseded": 0, "requirements_unchanged": 0,
        "activities_inserted": 0, "activities_reactivated": 0,
        "activities_superseded": 0, "requirements_held_back": 0,
        "requirements_rekeyed": 0, "requirements_carried": 0,
        "requirements_outside_selection": 0, "review_reasons_saved": 0,
        "section_flags_raised": 0, "section_flags_already_open": 0, "sentences_recorded": 0,
        "corrections_applied": 0, "legacy_matched": 0, "legacy_closed": 0,
        "labels_pending": 0, "labels_corrected": 0, "labels_pending_cleared": 0,
    }
    held_back, kept, unplaced = [], [], []
    keys = {name: {f"REQ-{regulation_id}-{k}" for k in found}
            for name, found in (sentence_keys or {}).items()}

    # ALL content this regulation has ever had (open span or not) -- the
    # "has this exact text existed before" check that tells a resurrection
    # apart from genuinely new content.
    all_known = repo.get_all_requirements_for_regulation(regulation_id)
    # Only what's currently active -- what a fresh extraction's ref_keys are
    # actually diffed against.
    current = repo.get_current_requirements(regulation_id)

    activities_by_req = {}
    for a in activities:
        activities_by_req.setdefault(a.get("requirement_local_id"), []).append(a)

    seen_ref_keys = set()
    key_of = {r.get("requirement_local_id"): requirement_ref_key(regulation_id, r) for r in requirements}

    skip_retirement = any(f.get("step") == "extraction" for f in failed or [])
    full_clean_run = sentence_keys is not None and not selection and not skip_retirement and not keys.get("carried")
    legacy_matches = []
    if full_clean_run:                                   # OI-56: rows from UC-2's earlier pipeline
        placed = keys.get("text", set()) | keys.get("previous", set())
        legacy = {k: i for k, i in current.items() if k not in key_of.values() and k not in placed}
        legacy_matches = _match_legacy_rows(repo, regulation_id, requirements, legacy, all_known, current, counts)

    def reasons_of(r):
        dups = [key_of[d] for d in r.get("possible_duplicate_of") or [] if d in key_of]
        return _reasons(r) + ([f"possible duplicate of {', '.join(dups)}"] if dups else [])

    stored_labels = (repo.get_requirement_labels(list(current.values()))       # CHG-034
                     if current and hasattr(repo, "get_requirement_labels") else {})
    for r in requirements:
        ref_key = requirement_ref_key(regulation_id, r)
        if ref_key not in all_known:
            _carry_corrected_quote(repo, regulation_id, r, ref_key, all_known, current, counts)
        if ref_key not in all_known and r.get("quote_verified"):
            _convert_legacy_key(repo, regulation_id, r, ref_key, all_known, current, counts)
        seen_ref_keys.add(ref_key)

        if ref_key in current:
            counts["requirements_unchanged"] += 1
            _add_reasons(repo, "requirement", current[ref_key], reasons_of(r), counts)
            _apply_accepted_corrections(repo, current[ref_key], version_id, r,
                                        activities_by_req.get(r.get("requirement_local_id"), []), counts)
            if not _corrected(r, "wrong_label"):          # CHG-034: two runs must agree before a label changes
                _settle_labels(repo, current[ref_key], r, stored_labels, counts)
            continue

        its_activities = activities_by_req.get(r.get("requirement_local_id"), [])
        reason = _why_incomplete(r, its_activities)
        if reason:
            held_back.append({"requirement_local_id": r.get("requirement_local_id"),
                              "source_reference": r.get("source_reference", ""),
                              "reason": reason})
            continue

        if ref_key in all_known:
            requirement_id = all_known[ref_key]
            repo.open_requirement_span(requirement_id, version_id)
            counts["requirements_reactivated"] += 1
        else:
            requirement_id = repo.insert_requirement(
                regulation_id=regulation_id, version_id=version_id, ref_key=ref_key,
                title=r.get("title", ""), description=r.get("description", ""),
                source_reference=r.get("source_reference", ""),
                source_refs=r.get("source_refs") or [],
                requirement_type_name=r.get("requirement_type", ""),
                actor=r.get("actor", ""), nature=r.get("nature", ""),
                condition_text=r.get("condition", ""),
                cross_references=r.get("cross_references") or [],
                disposition=r.get("disposition", ""),
                disposition_reason=r.get("disposition_reason", ""),
                found_by=r.get("found_by", ""),      # element 6: where it first came from; never overwritten
            )
            counts["requirements_inserted"] += 1

        _add_reasons(repo, "requirement", requirement_id, reasons_of(r), counts)
        _sync_activities_for_requirement(repo, requirement_id, version_id, its_activities, counts)

    # Whatever was active before this run but never re-appeared -- superseded
    # (span closed), not deleted. Its activities cascade the same way.
    not_retired = 0
    for old_ref_key, requirement_id in current.items():
        if old_ref_key in seen_ref_keys:
            continue
        if sentence_keys is not None:
            if old_ref_key in keys.get("carried", ()):
                counts["requirements_carried"] += 1
                continue
            if old_ref_key in keys.get("text", ()):
                kept.append({"ref_key": old_ref_key,
                             "reason": "not found again, but its sentence is still in the text"})
                _add_reasons(repo, "requirement", requirement_id,
                             ["not found again by this run, but its sentence is still in the text"], counts)
                continue
        if selection:                   # OI-53: part of the regulation only, so nothing retires
            counts["requirements_outside_selection"] += 1
            continue
        if sentence_keys is not None:
            if old_ref_key not in keys.get("previous", ()):
                if full_clean_run:                       # OI-56: a legacy row no new requirement matched: closed
                    repo.mark_requirement_superseded(requirement_id, version_id)
                    counts["legacy_closed"] += 1
                    for activity_id in repo.get_activities_for_requirement(requirement_id):
                        repo.mark_activity_superseded(activity_id, version_id)
                        counts["activities_superseded"] += 1
                    continue
                unplaced.append({"ref_key": old_ref_key,
                                 "reason": "not placed in either version's text"})
                continue
        if skip_retirement:
            not_retired += 1
            continue
        repo.mark_requirement_superseded(requirement_id, version_id)
        counts["requirements_superseded"] += 1
        for activity_id in repo.get_activities_for_requirement(requirement_id):
            repo.mark_activity_superseded(activity_id, version_id)
            counts["activities_superseded"] += 1

    for flag in flagged_sections or []:
        raised = repo.raise_review_flag(regulation_id, version_id, flag.get("document") or "main_body",
                                        str(flag.get("reference") or ""), flag.get("check", ""), _flag_detail(flag))
        counts["section_flags_raised" if raised else "section_flags_already_open"] += 1

    for s in sentences_without_requirement or []:
        if repo.record_sentence_without_requirement(regulation_id, version_id, s["sentence_key"], s.get("reason", "")):
            counts["sentences_recorded"] += 1

    counts["requirements_held_back"] = len(held_back)
    logger.info(f"Requirement/Activity sync for regulation {regulation_id}, version "
               f"{version_id}: {counts}")
    if held_back:
        logger.warning(f"Run incomplete: {len(held_back)} requirement(s) held back, to be "
                       f"redone next run: {held_back}")
    if selection:
        logger.info(f"Selection run: {counts['requirements_outside_selection']} stored requirement(s) "
                    f"outside it left open; retiring waits for a run of the whole regulation")
    if skip_retirement:
        logger.warning(f"Extraction failed for part of the regulation: no requirement retired "
                       f"this run ({not_retired} would have been); retiring waits for a clean run")
    if kept or unplaced:
        logger.warning(f"Kept open for review: {len(kept)} requirement(s) not found again whose "
                       f"sentence is still in the text, {len(unplaced)} not placed in either "
                       f"version: {kept + unplaced}")
    return {**counts, "complete": not held_back, "held_back": held_back,
            "retirement_skipped": skip_retirement, "requirements_not_retired": not_retired,
            "kept": kept, "unplaced": unplaced, "selection": selection, "legacy_matches": legacy_matches}

"""Feedback loop 2 (CHG-028): a client's corrections to a result, as structured findings, applied by key.

One finding:
    {"kind": one of KINDS,
     "requirement": the requirement's key: its sentence_key ("6cc1f4d219") or the saved form
                    ("REQ-<regulation_id>-6cc1f4d219"); every kind except "missed",
     "value": the corrected value(s), from fixed lists only (see below),
     "comment": optional free text for people (at most COMMENT_MAX characters)}

    missed             value: {"quote": the duty's words, as written in the regulation} plus, optionally,
                       "disposition", "nature", "requirement_type". The requirement is the quote itself.
    not_a_requirement  no value. The row is kept, marked, and given no activity.
    wrong_label        value: one or more of "disposition", "nature", "requirement_type".
    wrong_activity     value: one or more of "activity_needed" (true/false), "frequency_type", "priority".
    bad_quote          value: {"quote": the right words, as written in the regulation}. The requirement's key
                       is rebuilt from the new quote's sentence.

Who sent it (client, person) are arguments, never fields of a finding: an API takes them from its login
(docs: FEEDBACK_LOOPS_PLAN.md, API design note), so one client can't file findings as another.

What keeps a finding from injecting anything (OI-45):
- only fixed-list values and quotes found in the regulation's own text change a result;
- the comment is returned for people to read and never reaches a model: the activity step sends a requirement's
  ID and description only, and a missed requirement's description is its verified quote;
- a finding applies to the result it was sent with (that client's results) and nothing else.
Storing and reapplying (CHG-030, CHG-035 element 7, a prototype: UC-2's database is a demo stopgap and how storage
works overall isn't decided): with storage on, findings are stored in RequirementFeedback and reapplied on every later
run. A received finding changes only its client's returned results; only one a reviewer accepted as general changes
the shared register. The client is a label, normalised by client_key (no client table, no login yet).
"""
from __future__ import annotations

import copy
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from processor.activity_analyzer import _FREQUENCY_TYPES, _PRIORITIES
from processor.requirement_analyzer import (
    _DISPOSITIONS, _NATURES, _list_item_quote, _quote_sentence)
from processor.requirement_ids import sentence_key

KINDS = ("missed", "not_a_requirement", "wrong_label", "wrong_activity", "bad_quote")
REQUIREMENT_KINDS = ("missed", "not_a_requirement", "wrong_label", "bad_quote")   # applied before activities
FREQUENCY_TYPES, PRIORITIES = _FREQUENCY_TYPES, _PRIORITIES        # the activity step's own lists
COMMENT_MAX = 1000
QUOTE_MAX = 4000
MAX_FINDINGS = 500
WHO_MAX = 200
NOT_A_REQUIREMENT = "not a requirement"

_FIELDS = {"kind", "requirement", "value", "comment"}
_VALUE_FIELDS = {
    "missed": {"quote", "disposition", "nature", "requirement_type"},
    "not_a_requirement": set(),
    "wrong_label": {"disposition", "nature", "requirement_type"},
    "wrong_activity": {"activity_needed", "frequency_type", "priority"},
    "bad_quote": {"quote"},
}
_KEY = re.compile(r"^(?:REQ-\d+-)?([0-9a-f]{10})$")


class FeedbackError(ValueError):
    """The call itself is wrong (no client, findings not a list, too many). A wrong finding is rejected, not raised."""


def _who(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > WHO_MAX:
        raise FeedbackError(f"{name} must be a non-empty string of at most {WHO_MAX} characters")
    return value.strip()


def check_sender(client, person) -> Tuple[str, str]:
    return _who(client, "client"), _who(person, "person")


def client_key(name: str) -> str:
    """The stored form of a client's label (option 1, a prototype): trimmed, case-folded, runs of spaces, hyphens and
    underscores as one space, so "Bank A", "bank-a" and " BANK_A " are one client. The one place client identity is
    decided: a real client id (from a login) replaces this later."""
    return re.sub(r"[\s\-_]+", " ", _who(name, "client").casefold()).strip()


def comment_flag(comment) -> List[str]:
    """The phrases in a client's comment that are addressed to a model or an automated reader (the documents'
    injection screen). Comments never reach a model; the flag warns the person reviewing the correction. It never
    blocks the correction."""
    if not comment or not isinstance(comment, str):
        return []
    from processor.requirement_analyzer import _injection_hits
    return _injection_hits(comment)


def to_rows(valid: List[Tuple[int, dict]], regulation_id: int) -> List[dict]:
    """Validated findings in RequirementFeedback's shape (ref_key in the saved REQ- form; value as JSON; the
    comment's injection phrases, if any, in comment_flag)."""
    import json
    return [{"ref_key": f"REQ-{regulation_id}-{_key_of(f)}" if f["kind"] != "missed" else None,
             "kind": f["kind"], "value": json.dumps(f.get("value") or {}, ensure_ascii=False),
             "comment": f.get("comment") or None,
             "comment_flag": "; ".join(comment_flag(f.get("comment")))[:400] or None} for _, f in valid]


MAX_EXAMPLES = 8                 # per prompt (CHG-031)


def prompt_examples(rows: List[dict]) -> Dict[str, List[dict]]:
    """Accepted general corrections as examples for the model (CHG-031): {"extraction": [...], "classification":
    [...]}. Extraction learns from missed duties ("record") and rows that weren't requirements ("don't record");
    classification from label corrections. Only fixed-list values and the statement (a missed duty's quote, or the
    corrected row's statement) go in; comments never do. A statement with an injection phrase is skipped; each is
    capped at 300 characters; at most MAX_EXAMPLES per prompt, in the order given (the regulation's own first)."""
    import json
    from processor.prompt_fence import detail
    from processor.requirement_analyzer import _injection_hits
    out: Dict[str, List[dict]] = {"extraction": [], "classification": []}
    for row in rows:
        value = json.loads(row["value"]) if row.get("value") else {}
        statement = value.get("quote") if row["kind"] == "missed" else row.get("statement")
        if not statement or _injection_hits(statement):
            continue
        statement = detail(statement)
        labels = {k: value[k] for k in ("disposition", "requirement_type") if k in value}
        if row["kind"] == "missed":
            out["extraction"].append({"statement": statement, "correction": "should have been recorded"})
            if labels:
                out["classification"].append({"statement": statement, "correct": labels})
        elif row["kind"] == "not_a_requirement":
            out["extraction"].append({"statement": statement, "correction": "not a requirement: don't record it"})
        elif row["kind"] == "wrong_label" and labels:
            out["classification"].append({"statement": statement, "correct": labels})
    return {k: v[:MAX_EXAMPLES] for k, v in out.items()}


def apply_stored(result: dict, rows: List[dict], *, requirement_types: List[str], block: str = "feedback",
                 kinds: Tuple[str, ...] = KINDS) -> dict:
    """A copy of `result` with stored findings (RequirementFeedback rows) applied, reported in result[block]: applied,
    not_applied (its requirement isn't in this run, e.g. the text changed; it stays stored) and rejected (no longer
    valid, e.g. a requirement type removed). Each row's own client and person are stamped on what it changes."""
    import json
    out = copy.deepcopy(result)
    out.setdefault("requirements", [])
    report = out.get(block) or {"applied": [], "not_applied": [], "rejected": []}
    for row in rows:
        if row["kind"] not in kinds:
            continue
        index = f"stored:{row['feedback_id']}"
        finding = {"kind": row["kind"], "value": json.loads(row["value"]) if row.get("value") else {}}
        if row.get("ref_key"):
            finding["requirement"] = row["ref_key"]
        if row.get("comment"):
            finding["comment"] = row["comment"]
        why = _shape(finding, requirement_types)
        if why:
            report["rejected"].append({"index": index, "kind": row["kind"], "reason": why})
            continue
        applier = _Applier(out, requirement_types, row.get("client") or "", row.get("person") or "")
        applier.stamp.update(status=row.get("status"), scope=row.get("scope"))
        applier.apply([(index, finding)])
        report["applied"] += [dict(a, status=row.get("status"), scope=row.get("scope")) for a in applier.applied]
        for r in applier.rejected:
            missing = r["reason"] in ("no requirement with that key in this result",
                                      "the quote isn't in the regulation's text that was analysed")
            report["not_applied" if missing else "rejected"].append(r)
    out[block] = report
    return out


def _check_list(findings) -> list:
    if not isinstance(findings, list):
        raise FeedbackError("findings must be a list")
    if len(findings) > MAX_FINDINGS:
        raise FeedbackError(f"at most {MAX_FINDINGS} findings at a time, got {len(findings)}")
    return findings


def _labels(value: dict, requirement_types: List[str]) -> Optional[str]:
    """Why the label fields are wrong, or None."""
    for field, allowed in (("disposition", _DISPOSITIONS), ("nature", _NATURES),
                           ("requirement_type", tuple(requirement_types))):
        if field in value and value[field] not in allowed:
            return f"{field} must be one of {list(allowed)}"
    return None


def _shape(f, requirement_types: List[str]) -> Optional[str]:
    """Why the finding is malformed, or None. Checks the finding alone, not the result."""
    if not isinstance(f, dict):
        return "a finding must be an object"
    if set(f) - _FIELDS:
        return f"unknown field(s) {sorted(set(f) - _FIELDS)}"
    kind = f.get("kind")
    if kind not in KINDS:
        return f"kind must be one of {list(KINDS)}"
    comment = f.get("comment", "")
    if not isinstance(comment, str) or len(comment) > COMMENT_MAX:
        return f"comment must be text of at most {COMMENT_MAX} characters"
    if kind == "missed":
        if "requirement" in f:
            return "a missed requirement has no key yet: leave 'requirement' out"
    elif not isinstance(f.get("requirement"), str) or not _KEY.match(f["requirement"].strip()):
        return "requirement must be a requirement's key (its sentence_key, or REQ-<regulation_id>-<sentence_key>)"
    value = f.get("value", {})
    if not isinstance(value, dict):
        return "value must be an object"
    if set(value) - _VALUE_FIELDS[kind]:
        return f"value field(s) {sorted(set(value) - _VALUE_FIELDS[kind])} don't apply to {kind}"
    if kind in ("wrong_label", "wrong_activity") and not value:
        return f"{kind} needs at least one of {sorted(_VALUE_FIELDS[kind])}"
    if kind in ("missed", "bad_quote"):
        quote = value.get("quote")
        if not isinstance(quote, str) or not quote.strip() or len(quote) > QUOTE_MAX:
            return f"value.quote must be the regulation's own words, at most {QUOTE_MAX} characters"
    bad = _labels(value, requirement_types)
    if bad:
        return bad
    if "activity_needed" in value and not isinstance(value["activity_needed"], bool):
        return "activity_needed must be true or false"
    if "frequency_type" in value and value["frequency_type"] not in FREQUENCY_TYPES:
        return f"frequency_type must be one of {list(FREQUENCY_TYPES)}"
    if "priority" in value and value["priority"] not in PRIORITIES:
        return f"priority must be one of {list(PRIORITIES)}"
    return None


def validate(findings, requirement_types: List[str]) -> Tuple[List[Tuple[int, dict]], List[dict]]:
    """(valid as (index, finding), rejected as {"index", "reason"}): the checks that need no result. The same for
    record_feedback and an analysis's feedback= input, and for a future API."""
    valid, rejected = [], []
    for i, f in enumerate(_check_list(findings)):
        why = _shape(f, requirement_types)
        if why:
            rejected.append({"index": i, "kind": f.get("kind") if isinstance(f, dict) else None, "reason": why})
        else:
            valid.append((i, f))
    return valid, rejected


def _key_of(f: dict) -> str:
    return _KEY.match(f["requirement"].strip()).group(1)


def _anchor(quote: str, source: str) -> Optional[Tuple[str, str]]:
    """(sentence, quote as kept) if the quote is in `source`, the same way extraction checks a model's quote."""
    sentence = _quote_sentence(quote, source)
    if sentence is not None:
        return sentence, quote
    listed = _list_item_quote(quote, source)
    return listed if listed else None


def _occurrence(rows: List[dict], row: dict) -> int:
    """The row's place among the verified rows from the same sentence of the same document, counting itself."""
    same = [r for r in rows if r is not row and r.get("quote_verified")
            and (r.get("source_document") or "main_body") == (row.get("source_document") or "main_body")
            and r.get("id_sentence") == row["id_sentence"]]
    taken = {r.get("id_occurrence") for r in same}
    n = 1
    while n in taken:
        n += 1
    return n


def _rekey(rows: List[dict], row: dict) -> None:
    row["id_occurrence"] = _occurrence(rows, row)
    row["sentence_key"] = sentence_key(row.get("source_document"), row["id_sentence"], row["id_occurrence"])


class _Applier:
    def __init__(self, result: dict, requirement_types: List[str], client: str, person: str):
        self.result = result
        self.types = requirement_types
        self.stamp = {"client": client, "person": person,
                      "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self.applied: List[dict] = []
        self.rejected: List[dict] = []

    # ---- lookups ---------------------------------------------------------------------------------------------- #
    def _rows(self) -> List[dict]:
        return self.result["requirements"]

    def _row(self, key: str) -> Optional[dict]:
        return next((r for r in self._rows() if r.get("sentence_key") == key), None)

    def _activities(self, local_id: str) -> List[dict]:
        """The row's activity decisions: one 'not needed', or one or more activities."""
        return [a for a in self.result.get("activities") or [] if a.get("requirement_local_id") == local_id]

    def _no_activity(self, row: dict, why: str, changes: List[dict]) -> None:
        """Replaces the row's activities with one 'not needed' decision, keeping the old ones in the changes."""
        mine = self._activities(row["requirement_local_id"])
        if not any(a.get("activity_needed") for a in mine):
            return
        changes.append({"field": "activities", "from": [dict(a) for a in mine], "to": "not needed"})
        kept = [a for a in self.result["activities"] if a not in mine]
        self.result["activities"] = kept + [{"requirement_local_id": row["requirement_local_id"],
                                             "activity_needed": False, "why_not": why}]

    def _chunk_documents(self) -> Dict[int, str]:
        return {r.get("chunk_id"): r.get("source_document") or "main_body" for r in self._rows()}

    # ---- recording -------------------------------------------------------------------------------------------- #
    def _reject(self, i: int, f: dict, reason: str) -> None:
        self.rejected.append({"index": i, "kind": f.get("kind"), "reason": reason})

    def _done(self, i: int, f: dict, row: Optional[dict], changes: List[dict], **extra) -> None:
        entry = {"index": i, "kind": f["kind"], "requirement": row.get("sentence_key") if row else None,
                 "requirement_local_id": row.get("requirement_local_id") if row else None,
                 "changes": changes, **extra}
        if f.get("comment"):
            entry["comment"] = f["comment"]          # for people only; never put on a row a model reads
            flagged = comment_flag(f["comment"])
            if flagged:
                entry["comment_flagged"] = flagged   # wording addressed to a model: a warning for the reviewer
        self.applied.append(entry)
        if row is not None:
            row.setdefault("feedback", []).append({"kind": f["kind"], "changes": changes, **self.stamp})

    @staticmethod
    def _set(row: dict, field: str, new, changes: List[dict]) -> None:
        old = row.get(field)
        if old != new:
            row[field] = new
            changes.append({"field": field, "from": old, "to": new})

    # ---- the five kinds --------------------------------------------------------------------------------------- #
    def missed(self, i: int, f: dict) -> None:
        value = f.get("value", {})
        quote = value["quote"].strip()
        found = None
        for chunk_id, text in sorted((self.result.get("chunk_texts") or {}).items(), key=lambda kv: int(kv[0])):
            anchored = _anchor(quote, text)
            if anchored:
                found = (int(chunk_id), text, *anchored)
                break
        if not found:
            self._reject(i, f, "the quote isn't in the regulation's text that was analysed")
            return
        chunk_id, text, sentence, kept = found
        rows = self._rows()
        document = self._chunk_documents().get(chunk_id, "main_body")
        same = [r.get("sentence_key") for r in rows if r.get("id_sentence") == sentence
                and (r.get("source_document") or "main_body") == document]
        neighbours = [r for r in rows if r.get("chunk_id") == chunk_id and r.get("source_reference")]
        at = text.find(kept)
        nearest = min(neighbours, key=lambda r: abs(text.find(r.get("quote") or "\0") - at), default=None)
        number = 1 + max((int(r["requirement_local_id"][1:]) for r in rows
                          if str(r.get("requirement_local_id", "")).startswith("R")), default=0)
        row = {"requirement_local_id": f"R{number:04d}", "chunk_id": chunk_id, "source_document": document,
               "description": kept, "title": "",
               "source_reference": nearest["source_reference"] if nearest else "",
               "requirement_type": value.get("requirement_type", ""), "actor": "",
               "nature": value.get("nature", ""), "condition": "", "cross_references": [],
               "cross_reference_kinds": [], "disposition": value.get("disposition", ""),
               "disposition_reason": "added from client feedback",
               "needs_manual_review": not ("disposition" in value and "requirement_type" in value),
               "quote": kept, "quote_verified": True, "id_sentence": sentence,
               "language": nearest.get("language", "") if nearest else "", "found_by": "client feedback"}
        if row["source_reference"]:
            row["source_refs"] = [{"source_document": document, "source_reference": row["source_reference"]}]
        if row["needs_manual_review"]:
            row["review_reasons"] = ["added from client feedback without a disposition and type"]
        _rekey(rows, row)
        rows.append(row)
        self._done(i, f, row, [{"field": "requirement", "from": None, "to": "added"}],
                   **({"same_sentence_as": same} if same else {}))

    def not_a_requirement(self, i: int, f: dict, row: dict) -> None:
        changes: List[dict] = []
        self._set(row, "feedback_status", NOT_A_REQUIREMENT, changes)
        self._no_activity(row, "marked not a requirement by client feedback", changes)
        self._done(i, f, row, changes)

    def wrong_label(self, i: int, f: dict, row: dict) -> None:
        changes: List[dict] = []
        for field, new in f["value"].items():
            self._set(row, field, new, changes)
        if any(c["field"] == "disposition" for c in changes):
            self._set(row, "disposition_reason", "corrected by client feedback", changes)
        self._done(i, f, row, changes)

    def bad_quote(self, i: int, f: dict, row: dict) -> None:
        quote = f["value"]["quote"].strip()
        source = (self.result.get("chunk_texts") or {}).get(row.get("chunk_id"))
        if source is None:
            source = (self.result.get("chunk_texts") or {}).get(str(row.get("chunk_id")), "")
        anchored = _anchor(quote, source)
        if not anchored:
            self._reject(i, f, "the quote isn't in the requirement's section")
            return
        sentence, kept = anchored
        old_key = row.get("sentence_key")
        changes: List[dict] = []
        self._set(row, "quote", kept, changes)
        self._set(row, "quote_verified", True, changes)
        row["id_sentence"] = sentence
        if row.get("review_reasons"):
            row["review_reasons"] = [r for r in row["review_reasons"] if r != "quote not found"]
        _rekey(self._rows(), row)
        if row["sentence_key"] != old_key:
            changes.append({"field": "sentence_key", "from": old_key, "to": row["sentence_key"]})
        self._done(i, f, row, changes)

    def wrong_activity(self, i: int, f: dict, row: dict) -> None:
        value = f["value"]
        mine = self._activities(row["requirement_local_id"])
        if not mine:
            self._reject(i, f, "the requirement has no activity decision in this result")
            return
        needed = [a for a in mine if a.get("activity_needed")]
        if not needed and ("frequency_type" in value or "priority" in value) and value.get("activity_needed") is not True:
            self._reject(i, f, "the requirement has no activity whose frequency or priority could be corrected")
            return
        changes: List[dict] = []
        if value.get("activity_needed") is False:
            self._no_activity(row, "no activity needed, per client feedback", changes)
        elif value.get("activity_needed") is True and not needed:
            # no model is asked from feedback: a person designs the activity
            for a in mine:
                self._set(a, "needs_manual_review", True, changes)
                a["review_reasons"] = list(a.get("review_reasons") or []) + ["client feedback: an activity is needed"]
        if value.get("activity_needed") is not False:
            for a in needed:
                for field in ("frequency_type", "priority"):
                    if field in value:
                        self._set(a, field, value[field], changes)
        self._done(i, f, row, changes)

    def apply(self, findings: List[Tuple[int, dict]]) -> None:
        for i, f in findings:
            if f["kind"] == "missed":
                self.missed(i, f)
                continue
            row = self._row(_key_of(f))
            if row is None:
                self._reject(i, f, "no requirement with that key in this result")
                continue
            if row.get("feedback_status") == NOT_A_REQUIREMENT and f["kind"] != "not_a_requirement":
                self._reject(i, f, "the requirement was marked not a requirement")
                continue
            getattr(self, f["kind"])(i, f, row)


def apply(result: dict, findings, *, client: str, person: str, requirement_types: List[str],
          kinds: Tuple[str, ...] = KINDS, _validated=None) -> dict:
    """A copy of `result` with the findings applied, and a "feedback" block: client, person, at, received, applied
    (what changed, with any comment), rejected (index and reason). The original result is left as it was."""
    client, person = check_sender(client, person)
    valid, rejected = _validated if _validated is not None else validate(findings, requirement_types)
    out = copy.deepcopy(result)
    out.setdefault("requirements", [])
    applier = _Applier(out, requirement_types, client, person)
    applier.apply([(i, f) for i, f in valid if f["kind"] in kinds])
    previous = out.get("feedback") or {}
    out["feedback"] = {
        "client": client, "person": person, "at": applier.stamp["at"],
        "received": previous.get("received", len(findings)),
        "applied": (previous.get("applied") or []) + applier.applied,
        "rejected": sorted((previous.get("rejected") or []) + rejected + applier.rejected,
                           key=lambda r: r["index"]),
        "saved": False,                                      # CHG-030: storing feedback waits for the database
    }
    return out


def no_activity(row: dict) -> dict:
    """The activity decision of a row marked not a requirement: it is never sent to activity design."""
    return {"requirement_local_id": row["requirement_local_id"], "activity_needed": False,
            "why_not": "marked not a requirement by client feedback"}

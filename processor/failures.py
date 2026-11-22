"""What failed in a run (CHG-012): one failed[] entry per piece of work that got no
usable answer, and the run's status. A failure is reported, never read as "nothing found".
"""
import re
from typing import List, Optional

import requests

from processor.llm_client import UnreadableReply


def describe(exc: Exception) -> tuple:
    """(reason, tries) for a call that failed."""
    tries = getattr(exc, "attempts", 1)
    after = f"after {tries} {'try' if tries == 1 else 'tries'}"
    if isinstance(exc, UnreadableReply):
        return "unreadable reply", 1
    if isinstance(exc, requests.exceptions.Timeout):
        return f"timed out {after}", tries
    if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
        return f"server error (HTTP {exc.response.status_code}) {after}", tries
    match = re.search(r"HTTP (\d{3})", str(exc))
    if match:
        return f"server error (HTTP {match.group(1)}) {after}", tries
    return f"call failed ({type(exc).__name__}) {after}", tries


def too_long(splits: int) -> str:
    return f"reply too long after {splits} split{'' if splits == 1 else 's'}" if splits \
        else "reply too long"


def entry(step: str, section, reference: str, document: str, reason: str, attempts: int,
          requirement: Optional[str] = None) -> dict:
    """step: extraction, classification, duplicate_check, activity_design or save."""
    out = {"section": section, "reference": reference, "document": document, "step": step,
           "reason": reason, "attempts": attempts}
    if requirement is not None:
        out["requirement"] = requirement
    return out


def status(failed: List[dict]) -> str:
    return "completed_with_errors" if failed else "completed"

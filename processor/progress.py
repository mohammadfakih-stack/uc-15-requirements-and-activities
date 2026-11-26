"""Progress reports for a caller watching a run (the API service, A5): which step the analysis is on, and how many
of that step's items (sections or batches) are done. Reporting only: without a hook nothing happens, and the
analysis is the same either way.

    on_progress(step, done, total)    # e.g. ("extraction", 3, 40); a step with no items reports (step, 0, 0)
"""
import logging
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)

STEPS = ("reading", "extraction", "quotes", "gap check", "classification", "reviewer", "duplicates", "activities",
         "saving")
REQUIREMENT_STEPS = STEPS[:7]                 # a requirements-only run ends after the duplicate check

Hook = Optional[Callable[[str, int, int], None]]


def report(hook: Hook, step: str, done: int = 0, total: int = 0) -> None:
    """Calls the hook; a failing hook is logged and never stops the analysis."""
    if hook is None:
        return
    try:
        hook(step, done, total)
    except Exception as e:                    # progress is a convenience: the run goes on without it
        logger.warning(f"progress hook failed at {step!r}: {type(e).__name__}: {e}")


def counting(hook: Hook, step: str, total: int, fn: Callable) -> Callable:
    """`fn`, reporting the step at the start and once more as each item finishes (whether it worked or not). For
    pool.map, which keeps its results in order, so wrapping changes nothing else."""
    report(hook, step, 0, total)
    if hook is None:
        return fn
    lock, done = threading.Lock(), [0]

    def run(item):
        try:
            return fn(item)
        finally:
            with lock:
                done[0] += 1
                n = done[0]
            report(hook, step, n, total)
    return run

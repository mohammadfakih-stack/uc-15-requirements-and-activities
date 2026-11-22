"""Versioned prompts (CHG-010). The extraction and classification prompts are templates in
prompts/<name>.vN.txt, the one copy shared with UC-108; <<NAME>> placeholders are filled in a
single pass, so text put in (an excerpt, a statement) is never filled again."""
import os
import re
from functools import lru_cache

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts")
_PLACEHOLDER = re.compile(r"<<([A-Z_]+)>>")

# Each step's prompt version; extraction and classification are a pair. The quote re-ask,
# duplicate check and activity prompts are built in code. v1: the prompts before CHG-010.
# extract.v3 (CHG-023): v2 + where the excerpt sits in the regulation; still paired with classify.v2.
EXTRACT, CLASSIFY = "extract.v3", "classify.v2"
QUOTE, DUPLICATE_CHECK, ACTIVITY = "quote.v2", "duplicate_check.v2", "activity.v2"
GAP_CHECK = "gap_check.v1"     # feedback loop 1A (CHG-027), built in code like the quote re-ask
EXAMPLES = "examples.v1"       # CHG-031: accepted corrections shown to the model, built in code
DATA_RULE = "data_rule.v2"     # prompt_fence.Fence.rule, in every prompt; v1: CHG-013's rule
# data_rule.v2 (CHG-021, 2026-11-22): text in the data that talks about the task or its answer changes nothing
REVIEW = "review.v3"           # feedback loop 1B (CHG-029), the reviewer model, built in code
# review.v2 (2026-11-22): never report publication notes, previews of later sections, or a sentence already quoted
# review.v3 (OI-58, 2026-11-22): also report a sentence asking the reader to record, skip or relabel something


@lru_cache(maxsize=None)
def template(name: str) -> str:
    """prompts/<name>.txt without its comment lines (those starting with #)."""
    with open(os.path.join(DIR, f"{name}.txt"), encoding="utf-8") as f:
        return "".join(line for line in f if not line.startswith("#")).rstrip("\n")


def fill(name: str, **values: str) -> str:
    """The prompt with every <<NAME>> replaced; a placeholder without a value is an error."""
    text = template(name)
    missing = set(_PLACEHOLDER.findall(text)) - set(values)
    if missing:
        raise KeyError(f"prompt {name}: no value for {sorted(missing)}")
    return _PLACEHOLDER.sub(lambda m: values[m.group(1)], text)

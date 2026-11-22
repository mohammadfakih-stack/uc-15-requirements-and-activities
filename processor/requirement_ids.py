"""A requirement's ID from the regulation's own sentence (CHG-017), shared by the analysis
core and the save step, so both build it the same way."""
import hashlib


def sentence_key(document: str, sentence: str, occurrence: int) -> str:
    """sha256(document | sentence | occurrence)[:10]: the part of a requirement's ID that
    stays the same across models and runs. The save step prefixes REQ-{regulation_id}-."""
    basis = f"{document or 'main_body'}|{sentence}|{occurrence}"
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()[:10]

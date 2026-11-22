"""A fake LLM provider at the HTTP level, so the real client runs (call records,
usage callbacks). Imports no storage code, so it can be used where none may load."""
import json as _json
import re


def _answer(prompt):
    """One requirement, classified OBL, no duplicates, one activity."""
    if "<extraction_rules>" in prompt:
        return {"r": [{"t": "Report suspicious transactions.", "s": "Article 1", "a": "the bank",
                       "n": "mandatory", "c": "", "x": [], "p": "Reporting",
                       "q": "report every suspicious transaction"}]}
    if "<classification_rules>" in prompt:
        return {"r": [{"i": "R0001", "y": "Reporting", "h": "STR", "d": "OBL", "w": ""}]}
    if "<decision_rules>" in prompt:
        return {"a": [{"i": "R0001", "n": True, "acts": [
            {"c": "Reporting", "ti": "File STR", "d": "d", "dept": "Compliance", "f": "each",
             "ft": "Event-Driven", "p": "High", "e": ["receipt"]}]}]}
    return {"d": []}


class _Response:
    status_code = 200
    text = ""

    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


def fake_post(url, json=None, **kw):
    content = _json.dumps(_answer(json["messages"][-1]["content"]))
    return _Response({"model": json["model"], "provider": "P",
                      "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                      "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0001}})


def block(prompt, name):
    """The data inside a prompt's fenced <name_xxxxxx> block (CHG-013)."""
    return re.search(rf"<{name}_[0-9a-f]{{6}}>\n(.*?)\n</{name}_[0-9a-f]{{6}}>", prompt, re.S).group(1)

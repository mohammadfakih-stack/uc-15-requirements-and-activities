"""CHG-018: the duplicate check batches its pairs and reports whether every pair
was judged. Fakes only: no model, no network."""
import json
import os

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import processor.requirement_analyzer as ra_mod
from processor.llm_client import TruncatedResponseError
from processor.requirement_analyzer import RequirementAnalyzer
from tests.fake_provider import block


def _rows(n):
    return [{"requirement_local_id": f"R{i:04d}", "description": f"statement {i}",
             "source_refs": [{"source_document": "main_body", "source_reference": f"Art {i}"}]}
            for i in range(1, n + 1)]


def _pairs_in(prompt):
    return json.loads(block(prompt, "candidate_pairs"))


@pytest.fixture
def analyzer(monkeypatch):
    monkeypatch.setattr(ra_mod, "_DUP_USE_VECTORS", False)
    a = RequirementAnalyzer()
    a.calls = []

    def answer(pairs, dup=lambda p: False):
        return json.dumps({"d": [{"a": p["a"], "b": p["b"], "dup": dup(p), "c": "high", "w": ""}
                                 for p in pairs]})
    a.answer = answer
    return a


def _fake(analyzer, behaviour):
    def complete(step, prompt, **kw):
        pairs = _pairs_in(prompt)
        analyzer.calls.append(len(pairs))
        return behaviour(pairs)
    analyzer.llm.complete = complete


def test_pairs_go_in_batches_and_every_pair_is_judged(analyzer):
    _fake(analyzer, analyzer.answer)
    rows, report = analyzer._flag_cross_chunk_duplicates(_rows(16), "English")   # 120 pairs
    assert sorted(analyzer.calls) == [20, 100]
    assert report == {"status": "complete", "filter": "all_pairs",
                      "candidate_pairs": 120, "judged_pairs": 120, "over_limit": 0}
    assert len(rows) == 16


def test_a_truncated_batch_is_split_and_still_judged(analyzer):
    def behaviour(pairs):
        if len(pairs) > 50:
            raise TruncatedResponseError("too long")
        return analyzer.answer(pairs)
    _fake(analyzer, behaviour)
    _, report = analyzer._flag_cross_chunk_duplicates(_rows(16), "English")
    assert report["status"] == "complete" and report["judged_pairs"] == 120


def test_a_failed_batch_makes_the_check_partial(analyzer):
    def behaviour(pairs):
        if len(pairs) == 20:
            raise RuntimeError("timeout")
        return analyzer.answer(pairs)
    _fake(analyzer, behaviour)
    _, report = analyzer._flag_cross_chunk_duplicates(_rows(16), "English")
    assert report["status"] == "partial" and report["judged_pairs"] == 100


def test_every_batch_failing_is_reported_as_skipped(analyzer):
    def behaviour(pairs):
        raise RuntimeError("down")
    _fake(analyzer, behaviour)
    rows, report = analyzer._flag_cross_chunk_duplicates(_rows(16), "English")
    assert report["status"] == "skipped" and report["judged_pairs"] == 0 and len(rows) == 16


def test_a_duplicate_found_in_a_later_batch_is_merged(analyzer):
    last = ("R0015", "R0016")    # the 120th pair, in the second batch
    _fake(analyzer, lambda pairs: analyzer.answer(pairs, lambda p: (p["a"], p["b"]) == last))
    rows, report = analyzer._flag_cross_chunk_duplicates(_rows(16), "English")
    assert [r["requirement_local_id"] for r in rows][-1] == "R0015"
    assert rows[-1]["source_refs"][-1]["source_reference"] == "Art 16"


def test_no_candidates_needs_no_call(analyzer):
    _fake(analyzer, analyzer.answer)
    _, report = analyzer._flag_cross_chunk_duplicates(_rows(1), "English")
    assert report["status"] == "not_needed" and analyzer.calls == []


# ------------------------------------------------- OI-41: limits on large documents --

def test_report_counts_pairs_found_judged_and_over_the_limit(analyzer, monkeypatch):
    monkeypatch.setattr(ra_mod, "_DUP_MAX_PAIRS", 50)
    _fake(analyzer, analyzer.answer)
    rows, report = analyzer._flag_cross_chunk_duplicates(_rows(16), "English")   # 120 pairs found
    assert analyzer.calls == [50]                                                 # only 50 sent
    assert report == {"status": "partial", "filter": "all_pairs", "candidate_pairs": 120,
                      "judged_pairs": 50, "over_limit": 70}
    [f] = analyzer.failed
    assert f["step"] == "duplicate_check"
    assert f["reason"] == "pair limit reached (50): 70 of 120 pair(s) not judged"


def test_a_failed_batch_and_the_limit_are_both_named(analyzer, monkeypatch):
    monkeypatch.setattr(ra_mod, "_DUP_MAX_PAIRS", 110)
    def behaviour(pairs):
        if len(pairs) == 10:
            raise RuntimeError("timeout")
        return analyzer.answer(pairs)
    _fake(analyzer, behaviour)
    _, report = analyzer._flag_cross_chunk_duplicates(_rows(16), "English")
    assert (report["judged_pairs"], report["over_limit"]) == (100, 10)
    assert analyzer.failed[0]["reason"].endswith("pair limit reached (110): 20 of 120 pair(s) not judged")


class _Vectors:
    """Fake sentence vectors: requirement i gets the vector given for it."""
    def __init__(self, vecs):
        self.vecs = vecs

    def __call__(self, texts):
        import numpy as np
        v = np.array(self.vecs[:len(texts)], dtype=float)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_each_requirement_keeps_only_its_closest_matches_most_similar_first(monkeypatch):
    import numpy as np
    monkeypatch.setattr(ra_mod, "_DUP_USE_VECTORS", True)
    monkeypatch.setattr(ra_mod, "np", np, raising=False)
    monkeypatch.setattr(ra_mod, "_DUP_NEIGHBOURS", 2)
    # 8 near-identical requirements (a repetitive schedule) and one exact pair
    vecs = [[1, 0.01 * k, 0] for k in range(8)] + [[0, 0, 1], [0, 0.02, 1]]
    monkeypatch.setattr(ra_mod, "_dup_embed", _Vectors(vecs))
    pairs, how = RequirementAnalyzer()._candidate_dup_pairs(_rows(10))
    assert how == "similarity"
    assert len(pairs) < 28                          # all 8 alike would be 28 pairs; 2 neighbours each caps it
    assert all(sum(r in p for p in pairs) <= 4 for r in [f"R{i:04d}" for i in range(1, 9)])
    assert ("R0009", "R0010") in pairs              # the separate pair is still found
    assert all(a < b for a, b in pairs)             # earlier requirement first, as before (it survives a merge)


def test_similarities_in_blocks_give_the_same_pairs_as_one_table(monkeypatch):
    # OI-35: the table is worked out a few rows at a time; the pairs don't depend on the block size
    import numpy as np
    monkeypatch.setattr(ra_mod, "_DUP_USE_VECTORS", True)
    monkeypatch.setattr(ra_mod, "np", np, raising=False)
    vecs = [[1, 0.01 * k, 0] for k in range(8)] + [[0, 0, 1], [0, 0.02, 1]]
    monkeypatch.setattr(ra_mod, "_dup_embed", _Vectors(vecs))
    whole = RequirementAnalyzer()._candidate_dup_pairs(_rows(10))
    monkeypatch.setattr(ra_mod, "_DUP_BLOCK", 3)
    assert RequirementAnalyzer()._candidate_dup_pairs(_rows(10)) == whole


def test_without_vectors_every_pair_is_still_a_candidate(monkeypatch):
    monkeypatch.setattr(ra_mod, "_DUP_USE_VECTORS", False)
    pairs, how = RequirementAnalyzer()._candidate_dup_pairs(_rows(5))
    assert how == "all_pairs" and len(pairs) == 10

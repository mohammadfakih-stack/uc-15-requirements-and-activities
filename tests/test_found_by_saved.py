"""CHG-035 element 6: a requirement's found_by (gap check / review / client feedback) is saved when it is first
inserted, left empty for the extraction's own, and never overwritten later. In-memory store and a fake connection."""
from storage.mssql_repo import MSSQLRepository
from storage.requirement_activity_sync import requirement_ref_key, sync_requirements_and_activities
from tests.test_requirement_activity_spans import REGULATION_ID, FakeRepo, _req

NO_ACT = lambda *ids: [{"requirement_local_id": i, "activity_needed": False} for i in ids]


def _found_by(repo, r):
    rid = repo.get_all_requirements_for_regulation(REGULATION_ID)[requirement_ref_key(REGULATION_ID, r)]
    return repo.requirements[rid]["found_by"]


def test_found_by_is_saved_on_insert_and_empty_for_the_extraction():
    repo = FakeRepo()
    rows = [_req("R1", "The bank shall report."), dict(_req("R2", "Staff must produce books."), found_by="gap check"),
            dict(_req("R3", "Firms should test plans."), found_by="review"),
            dict(_req("R4", "The bank shall keep records."), found_by="client feedback")]
    sync_requirements_and_activities(repo, REGULATION_ID, 1, rows, NO_ACT("R1", "R2", "R3", "R4"))
    assert [_found_by(repo, r) for r in rows] == [None, "gap check", "review", "client feedback"]


def test_found_by_is_never_overwritten_by_a_later_run():
    repo = FakeRepo()
    first = dict(_req("R1", "Staff must produce books."), found_by="gap check")
    sync_requirements_and_activities(repo, REGULATION_ID, 1, [first], NO_ACT("R1"))
    later = dict(first)
    later.pop("found_by")                                         # this time the extraction found it
    out = sync_requirements_and_activities(repo, REGULATION_ID, 2, [later], NO_ACT("R1"))
    assert out["requirements_unchanged"] == 1 and _found_by(repo, first) == "gap check"


def test_the_real_insert_sets_found_by_in_the_same_transaction_only_when_given():
    executed = []

    class Cur:
        def execute(self, sql, params=()):
            executed.append((sql, params))

        def fetchone(self):
            return (11,)

    class Conn:
        commits = 0

        def cursor(self):
            return Cur()

        def commit(self):
            Conn.commits += 1

        def __enter__(self):
            return self

        def __exit__(self, *e):
            return False
    repo = MSSQLRepository({"driver": "x", "server": "x", "database": "x"})
    repo._connect = lambda *a, **k: Conn()
    repo.insert_requirement(1, 2, "REQ-1-a", "t", "d", "Article 1", [], found_by="review")
    assert ("UPDATE uc15.Requirement SET found_by = ? WHERE requirement_id = ?", ("review", 11)) in executed
    assert Conn.commits == 1                                      # insert, span and found_by: one commit
    executed.clear()
    repo.insert_requirement(1, 2, "REQ-1-b", "t", "d", "Article 1", [])
    assert not any("found_by" in s for s, _ in executed)

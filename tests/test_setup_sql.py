"""CHG-035 element 1: storage/setup.sql, the one-off database setup. Additions only, safe to run twice, and the same
columns and lists as UC-15's own code, so the two can't drift apart. No database."""
import re

from processor import feedback
from storage import llm_settings, setup

SQL = open(setup.SCRIPT, encoding="utf-8").read()
CODE = "\n".join(line for line in SQL.splitlines() if not line.strip().startswith("--"))
BATCHES = setup.batches()


def test_the_seven_usage_columns_match_the_code():
    for name, sql_type in llm_settings._RECORD_COLUMNS:
        assert re.search(rf"IF COL_LENGTH\('dbo\.llm_usage', '{name}'\) IS NULL ALTER TABLE dbo\.llm_usage ADD "
                         rf"{name} {re.escape(sql_type)} NULL;", CODE), name


def test_the_new_columns_and_tables_are_there():
    for table, column in (("Requirement", "review_reasons"), ("Activity", "review_reasons"),
                          ("Requirement", "found_by")):
        assert f"IF COL_LENGTH('dbo.{table}', '{column}') IS NULL ALTER TABLE dbo.{table} ADD {column}" in CODE
    for table in ("RegulationReviewFlag", "SentenceWithoutRequirement", "RequirementFeedback"):
        assert f"IF OBJECT_ID('dbo.{table}', 'U') IS NULL\nCREATE TABLE dbo.{table} (" in CODE


def test_every_change_checks_first_so_running_twice_is_harmless():
    for b in BATCHES:
        code = "\n".join(line for line in b.splitlines() if not line.strip().startswith("--")).strip()
        assert re.match(r"IF (COL_LENGTH\(.+\) IS NULL ALTER TABLE|OBJECT_ID\(.+\) IS NULL\nCREATE TABLE|"
                        r"NOT EXISTS \(SELECT 1 FROM sys\.indexes WHERE name = '\w+'\)\nCREATE )", code), code[:80]


def test_additions_only():
    assert not re.search(r"\b(DROP|DELETE|UPDATE|TRUNCATE|INSERT|MERGE|EXEC|EXECUTE|GRANT|REVOKE|DENY)\b", CODE, re.I)
    assert not re.search(r"ALTER\s+COLUMN", CODE, re.I)
    assert all(re.search(r"\bNULL;", line) for line in CODE.splitlines() if " ADD " in line)   # new columns nullable


def test_the_feedback_kinds_match_the_finding_format():
    kinds = re.search(r"CK_RequirementFeedback_Kind CHECK \(kind IN \((.*?)\)\)", CODE, re.S).group(1)
    assert sorted(re.findall(r"'(\w+)'", kinds)) == sorted(feedback.KINDS)


def test_one_open_flag_per_section_and_check():
    assert "UNIQUE NONCLUSTERED INDEX UQ_RegulationReviewFlag_OneOpenFlag" in CODE
    assert "WHERE cleared_at IS NULL" in CODE


def test_the_script_splits_into_batches_on_go_lines_only():
    assert len(BATCHES) == 18
    assert setup.batches("SELECT 'GOOD'\nGO\n-- only a comment\nGO\nSELECT 1") == ["SELECT 'GOOD'", "SELECT 1"]


def test_printing_the_script_needs_no_database(capsys, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_pyodbc(name, *a, **kw):
        if name == "pyodbc":
            raise AssertionError("printing must not connect")
        return real_import(name, *a, **kw)
    monkeypatch.setattr(builtins, "__import__", no_pyodbc)
    for i, b in enumerate(setup.batches(), start=1):
        print(f"-- batch {i}\n{b}\nGO\n")
    assert "CREATE TABLE dbo.RequirementFeedback" in capsys.readouterr().out

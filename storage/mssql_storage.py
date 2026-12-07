"""The storage layer on UC-15's own SQL Server database (schema uc15; tracker UC-15-T26, before that UC-2's database,
CHG-006): everything the analysis core reads from or writes to a database goes through this class
(processor/analysis.Storage). The schema is made by `python -m storage.migrate`, never by a run.
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Callable, List, Optional, Tuple

from processor import llm_models
from storage import db, llm_settings
from storage.mssql_repo import MSSQLRepository
from storage.requirement_activity_sync import sync_requirements_and_activities


class MSSQLStorage:
    def __init__(self, repo):
        self.repo = repo
        self._ready = False
        self.model_source = None
        self.usage_errors: List[str] = []

    def ready(self) -> None:
        """Raises StorageNotReady unless the database has every migration in storage/migrations/. Checked once,
        before any AI call; a run never changes the database's structure itself (CHG-035)."""
        if self._ready:
            return
        with self.repo._get_conn() as conn:
            missing = db.missing_migrations(conn.cursor())
        if missing:
            raise llm_settings.StorageNotReady(
                f"the database lacks migration(s) {', '.join(missing)}: run `python -m storage.migrate --apply` "
                f"first")
        self._ready = True

    def report(self) -> dict:
        """What the run should know about storage: where the model came from, and usage rows that couldn't be
        saved (the analysis is kept; its cost record is not)."""
        return {"model_source": self.model_source, "usage_not_recorded": len(self.usage_errors),
                "usage_errors": list(dict.fromkeys(self.usage_errors))[:5]}

    @classmethod
    def from_env(cls) -> "MSSQLStorage":
        """Connects with UC15_DB, else the MSSQL_* settings in .env (no username: Windows sign-in)."""
        return cls(MSSQLRepository(db.params()))

    def saved_model(self) -> dict:
        """The models a run uses: config/llm.yml only (2026-12-07: the saved-model setting is retired, as the API
        takes no model in requests)."""
        self.model_source = "config"
        return llm_models.default_models()

    # ---- the regulations and versions UC-15 has analysed (tracker UC-15-T26, design decision 4) --------------- #
    def record_source(self, regulation_id: Optional[int], version_id: Optional[int], content_sha256: str,
                      title: str = "", regulator: str = "", reference: str = "",
                      publication_date: str = "") -> Tuple[int, int]:
        """The (regulation_id, version_id) a job saves under, recorded in uc15.regulation and
        uc15.regulation_version. A library analysis keeps the library's IDs; a library record sent without a
        version, and an uploaded file, get IDs from uc15.local_id (far above any library ID). The same content
        sent again reuses its earlier version, so an uploaded file analysed twice is one regulation, not two."""
        def fit(value, width):
            value = (value or "").strip()
            return value[:width] or None
        with (self.repo.transaction() if hasattr(self.repo, "transaction") else nullcontext()):
            with self.repo._get_conn() as conn:
                cur = conn.cursor()

                def new_id() -> int:
                    cur.execute("SELECT NEXT VALUE FOR uc15.local_id")
                    return int(cur.fetchone()[0])

                if regulation_id is None:
                    cur.execute("SELECT TOP 1 v.regulation_id, v.version_id FROM uc15.regulation_version v JOIN "
                                "uc15.regulation r ON r.regulation_id = v.regulation_id WHERE r.source = 'upload' "
                                "AND v.content_sha256 = ? ORDER BY v.version_id DESC", (content_sha256,))
                    row = cur.fetchone()
                    if row:
                        return int(row[0]), int(row[1])
                    regulation_id, source = new_id(), "upload"
                else:
                    source = "library"
                cur.execute("SELECT 1 FROM uc15.regulation WHERE regulation_id = ?", (regulation_id,))
                labels = (fit(title, 500), fit(regulator, 300), fit(reference, 300))
                if cur.fetchone():
                    cur.execute("UPDATE uc15.regulation SET title = COALESCE(?, title), regulator = COALESCE(?, "
                                "regulator), reference = COALESCE(?, reference), updated_at = SYSUTCDATETIME() "
                                "WHERE regulation_id = ?", (*labels, regulation_id))
                else:
                    cur.execute("INSERT INTO uc15.regulation (regulation_id, source, title, regulator, reference) "
                                "VALUES (?, ?, ?, ?, ?)", (regulation_id, source, *labels))
                if version_id is None:
                    cur.execute("SELECT TOP 1 version_id FROM uc15.regulation_version WHERE regulation_id = ? AND "
                                "content_sha256 = ? ORDER BY version_id DESC", (regulation_id, content_sha256))
                    row = cur.fetchone()
                    if row:
                        return regulation_id, int(row[0])
                    version_id, version_source = new_id(), "upload"
                else:
                    version_source = "library"
                cur.execute("SELECT regulation_id FROM uc15.regulation_version WHERE version_id = ?", (version_id,))
                row = cur.fetchone()
                if row and int(row[0]) != regulation_id:
                    raise ValueError(f"version {version_id} belongs to regulation {row[0]}, not {regulation_id}")
                if not row:
                    cur.execute("INSERT INTO uc15.regulation_version (version_id, regulation_id, source, "
                                "content_sha256, publication_date) VALUES (?, ?, ?, ?, ?)",
                                (version_id, regulation_id, version_source, content_sha256, fit(publication_date, 50)))
                conn.commit()
                return regulation_id, version_id

    def requirement_types(self) -> List[str]:
        return self.repo.get_requirement_types()

    # ---- client corrections (CHG-030, element 7; a prototype) ---------------------------------------------- #
    def store_feedback(self, regulation_id: int, client: str, person: str, valid: list) -> List[int]:
        """Validated findings stored as received, client scope, in one transaction. Returns their ids."""
        from processor import feedback
        key = feedback.client_key(client)
        with (self.repo.transaction() if hasattr(self.repo, "transaction") else nullcontext()):
            return [self.repo.insert_feedback(regulation_id, row["ref_key"], key, person.strip(), row["kind"],
                                              row["value"], row["comment"], row["comment_flag"])
                    for row in feedback.to_rows(valid, regulation_id)]

    def client_feedback(self, regulation_id: int, client: str) -> List[dict]:
        from processor import feedback
        return self.repo.get_client_feedback(regulation_id, feedback.client_key(client))

    def example_corrections(self, regulation_id: int, limit: int = 40) -> List[dict]:
        """Accepted general corrections to show the model (CHG-031), this regulation's first."""
        return self.repo.get_example_feedback(regulation_id, limit)

    def feedback_queue(self, status: str = "received", regulation_id: int = None) -> List[dict]:
        """Stored corrections with this status, oldest first, for the reviewer (the API's review queue)."""
        return self.repo.list_feedback(status, regulation_id)

    def general_feedback(self, regulation_id: int) -> List[dict]:
        return self.repo.get_general_feedback(regulation_id)

    def review_feedback(self, feedback_id: int, decision: str, reviewer: str, scope: str = "client") -> bool:
        if decision not in ("accepted", "rejected") or scope not in ("client", "general"):
            raise ValueError("decision is accepted or rejected; scope is client or general")
        from processor import feedback
        return self.repo.review_feedback(feedback_id, decision, scope, feedback.check_sender("-", reviewer)[1])

    def sentences_without_requirement(self, regulation_id: int) -> set:
        """Sentence keys recorded as legitimately giving no requirement (OI-33, element 5)."""
        return self.repo.get_sentences_without_requirement(regulation_id)

    def open_requirement_keys(self, regulation_id: int) -> set:
        """The ref_keys of the regulation's open requirements (the save step's own read)."""
        return set(self.repo.get_current_requirements(regulation_id))

    def usage_recorder(self, step: str, regulation_id: Optional[int],
                       version_id: Optional[int], job_id: Optional[str] = None) -> Callable[[dict], None]:
        return llm_settings.make_usage_recorder(self.repo, table="uc15.llm_usage", job_id=job_id, step=step,
                                                regulation_id=regulation_id, version_id=version_id,
                                                on_error=lambda e: self.usage_errors.append(str(e)[:200]))

    def save(self, regulation_id: int, version_id: int, requirements: List[dict],
             activities: List[dict], failed: Optional[List[dict]] = None,
             sentence_keys: Optional[dict] = None, selection: bool = False,
             flagged_sections: Optional[List[dict]] = None,
             sentences_without_requirement: Optional[List[dict]] = None) -> dict:
        """The whole save in one transaction (CHG-035): all of it is committed, or none of it. Review reasons and
        section flags are saved with it (element 4)."""
        with (self.repo.transaction() if hasattr(self.repo, "transaction") else nullcontext()):
            return sync_requirements_and_activities(self.repo, regulation_id, version_id,
                                                    requirements, activities, failed=failed,
                                                    sentence_keys=sentence_keys, selection=selection,
                                                    flagged_sections=flagged_sections,
                                                    sentences_without_requirement=sentences_without_requirement)

"""The storage layer on UC-2's MSSQL database (CHG-006): everything the analysis core
reads from or writes to a database goes through this class
(processor/analysis.Storage).
"""
from __future__ import annotations

import os
from contextlib import nullcontext
from typing import Callable, List, Optional

from storage import llm_settings
from storage.mssql_repo import MSSQLRepository
from storage.requirement_activity_sync import sync_requirements_and_activities


class MSSQLStorage:
    def __init__(self, repo):
        self.repo = repo
        self._ready = False
        self.model_source = None
        self.usage_errors: List[str] = []

    def ready(self) -> None:
        """Raises StorageNotReady unless storage/setup.sql has been applied (CHG-035). Checked once, before any AI
        call; a run never changes the database's structure itself."""
        if self._ready:
            return
        missing = llm_settings.check_setup(self.repo)
        if missing:
            raise llm_settings.StorageNotReady(
                f"the database lacks what storage/setup.sql makes ({', '.join(missing)}): run "
                f"`python -m storage.setup --apply` first (writes need approval)")
        self._ready = True

    def report(self) -> dict:
        """What the run should know about storage: where the model came from, and usage rows that couldn't be
        saved (the analysis is kept; its cost record is not)."""
        return {"model_source": self.model_source, "usage_not_recorded": len(self.usage_errors),
                "usage_errors": list(dict.fromkeys(self.usage_errors))[:5]}

    @classmethod
    def from_env(cls) -> "MSSQLStorage":
        """Connects with the MSSQL_* settings in .env (no username: Windows sign-in)."""
        return cls(MSSQLRepository({
            "server": os.getenv("MSSQL_SERVER"), "database": os.getenv("MSSQL_DATABASE"),
            "username": os.getenv("MSSQL_USERNAME"), "password": os.getenv("MSSQL_PASSWORD"),
            "driver": os.getenv("MSSQL_DRIVER")}))

    def saved_model(self) -> dict:
        """The saved model; raises SettingsError if it can't be read (no quiet fallback)."""
        models, self.model_source = llm_settings.get_model_and_source(self.repo)
        return models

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
                       version_id: Optional[int]) -> Callable[[dict], None]:
        return llm_settings.make_usage_recorder(self.repo, step=step, regulation_id=regulation_id,
                                                version_id=version_id,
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

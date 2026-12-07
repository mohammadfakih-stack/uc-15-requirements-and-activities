"""UC-15's register on its own database (schema uc15, storage/migrations/): the connection, the requirement-type
lookups and Requirement/Activity versioning. It began as the part of UC-2's storage/mssql_repo.py that UC-15 used;
since 2026-12-07 (tracker UC-15-T26) every table is UC-15's own, under the uc15 schema, and nothing here touches
UC-2's database."""
from contextlib import contextmanager
from typing import Dict, List, Optional
import threading
import pyodbc
import json
import time
import logging

logger = logging.getLogger(__name__)

def _fit_column(value, width: int, what: str):
    """Model text into a bounded nvarchar column.

    SQL Server rejects an over-long value outright ("String or binary data would
    be truncated"), and one rejected row aborts the whole regulation's analysis.
    MEASURED 2026-09-25 on NCA's Data Cybersecurity Controls (regulation 47881):
    a 100+ character Activity.frequency -- "At least every 2 years for Public
    data, at least annually for Confidential, Secret, and Top Secret data" --
    against nvarchar(100) left 33 of 141 requirements stored and no activities.
    The full value is logged, so a clipped one can still be recovered.
    """
    if value is None or len(str(value)) <= width:
        return value
    logger.warning(f"{what} clipped to {width} chars (was {len(str(value))}): {value!r}")
    return str(value)[:width - 1] + "…"


class _Transaction:
    """The open transaction's connection as the repo methods see it: `with` neither commits nor closes, and
    commit() waits for the end of MSSQLRepository.transaction()."""

    def __init__(self, conn):
        self._conn = conn

    def cursor(self):
        return self._conn.cursor()

    def commit(self):
        pass

    def rollback(self):
        raise RuntimeError("a rollback inside a transaction() block: raise instead, so the whole block rolls back")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class MSSQLRepository:
    """MSSQL access for requirements, activities and their spans."""

    def __init__(self, conn_params: dict):
        self.conn_params = conn_params
        self._local = threading.local()          # the open transaction per thread (CHG-035)

    # ================================================================== #
    #  CONNECTION                                                          #
    # ================================================================== #

    @contextmanager
    def transaction(self):
        """One connection and one transaction for everything inside (CHG-035): every repo method called in the
        block, on this thread, uses it, and its own commit does nothing; the block commits once at the end, or
        rolls everything back if anything raises. A save is all or nothing. Nested blocks join the outer one.
        Outside a block the methods behave as before (UC-2's own use is unchanged)."""
        if getattr(self._local, "tx", None) is not None:
            yield
            return
        conn = self._connect()
        conn.autocommit = False
        self._local.tx = _Transaction(conn)
        try:
            yield
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            self._local.tx = None
            try:
                conn.close()
            except Exception:
                pass

    def _get_conn(self, retries: int = 4, delay: float = 8.0):
        tx = getattr(self._local, "tx", None) if hasattr(self, "_local") else None
        if tx is not None:
            return tx
        return self._connect(retries, delay)

    def _connect(self, retries: int = 4, delay: float = 8.0):
        # WINDOWS AUTH WHEN NO USERNAME IS SET.
        #
        # This used to interpolate UID/PWD unconditionally. With a local
        # SQLEXPRESS-style setup — where .env carries no MSSQL_USERNAME because
        # the connection is a Windows one — that produced the literal string
        # "UID=None;PWD=None;" and the driver rejected the login. The failure
        # names the user "None", which reads like a missing env var rather than
        # the wrong authentication mode.
        # UC15_DB (a whole connection string) or the MSSQL_* parts: storage/db.py.
        from storage import db
        conn_str = db.connection_string(self.conn_params)
        last_exc = None
        for attempt in range(retries):
            try:
                return pyodbc.connect(conn_str, timeout=30)
            except Exception as e:
                last_exc = e
                if attempt < retries - 1:
                    logger.warning(f"DB connect attempt {attempt+1}/{retries} failed, retrying in {delay}s: {e}")
                    time.sleep(delay)
        raise last_exc


    # ================================================================== #
    #  REQUIREMENT / ACTIVITY LOOKUPS                                      #
    # ================================================================== #

    def get_requirement_types(self) -> List[str]:
        """Every RequirementType name, in display order.

        The analyzer prompt must never hardcode this list -- it is a lookup
        table specifically so the taxonomy can change without a code or
        prompt edit. Callers pass the returned list into the analyzer; the
        analyzer itself stays DB-free, same reasoning as every other LLM
        client in this codebase.
        """
        try:
            with self._get_conn() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT name FROM uc15.RequirementType ORDER BY requirement_type_id")
                return [row[0] for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Failed to fetch requirement types: {e}")
            raise

    def get_requirement_type_id(self, name: str) -> Optional[int]:
        """Analyzer output only ever carries the TYPE NAME (it stays DB-free,
        same reasoning as get_requirement_types itself) -- this is the one
        place that turns it back into the FK id insert_requirement needs."""
        try:
            with self._get_conn() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT requirement_type_id FROM uc15.RequirementType WHERE name = ?", (name,))
                row = cursor.fetchone()
                return int(row[0]) if row else None
        except Exception as e:
            logger.error(f"Failed to look up requirement_type_id for {name!r}: {e}")
            return None


    # ================================================================== #
    #  REQUIREMENT / ACTIVITY VERSIONING                                   #
    #  See migrations/2026-09-08_requirement_activity_spans.sql and        #
    #  storage/requirement_activity_sync.py for the diff logic that        #
    #  calls these.                                                        #
    #                                                                       #
    #  Requirement/Activity are permanent, content-addressed catalogs --   #
    #  one row per distinct ref_key, ever, never duplicated, never         #
    #  deleted. Version lifecycle lives entirely in RequirementSpan/       #
    #  ActivitySpan instead: a requirement/activity can have MORE than one #
    #  span (one row per contiguous stretch of being active), which is     #
    #  what lets content that was superseded reappear later without        #
    #  hitting ref_key's UNIQUE constraint or misrepresenting the gap in   #
    #  between as "always active" -- see the migration file's docstring    #
    #  for the full reasoning.                                             #
    # ================================================================== #

    def get_all_requirements_for_regulation(self, regulation_id: int) -> Dict[str, int]:
        """{ref_key: requirement_id} for EVERY requirement this regulation has
        ever had, active or not -- the "has this exact content ever existed
        before" check. Distinguishes a resurrected requirement (reuse the
        id, open a new span) from genuinely new content (insert a new row).
        Deliberately unfiltered by span status, unlike get_current_requirements
        below."""
        try:
            with self._get_conn() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT ref_key, requirement_id FROM uc15.Requirement WHERE regulation_id = ?",
                    (regulation_id,))
                return {row[0]: row[1] for row in cursor.fetchall()}
        except Exception as e:
            logger.error(f"Failed to fetch all requirements for regulation "
                        f"{regulation_id}: {e}")
            raise

    def get_current_requirements(self, regulation_id: int) -> Dict[str, int]:
        """{ref_key: requirement_id} for every requirement with an OPEN span
        under this regulation -- what the sync diff compares a fresh
        extraction's ref_keys against to decide "unchanged" vs "needs a
        write"."""
        try:
            with self._get_conn() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT r.ref_key, r.requirement_id "
                    "FROM uc15.Requirement r "
                    "JOIN uc15.RequirementSpan s ON s.requirement_id = r.requirement_id "
                    "WHERE r.regulation_id = ? AND s.superseded_in_version_id IS NULL",
                    (regulation_id,))
                return {row[0]: row[1] for row in cursor.fetchall()}
        except Exception as e:
            logger.error(f"Failed to fetch current requirements for regulation "
                        f"{regulation_id}: {e}")
            raise

    def insert_requirement(self, regulation_id: int, version_id: int, ref_key: str,
                           title: str, description: str, source_reference: str,
                           source_refs: list, requirement_type_name: str = "",
                           actor: str = "", nature: str = "", condition_text: str = "",
                           cross_references: Optional[list] = None,
                           disposition: str = "", disposition_reason: str = "",
                           found_by: str = "") -> int:
        """Brand-new content: a Requirement row (permanent) plus its first
        RequirementSpan (opened at version_id), in one transaction -- a
        requirement must never exist without at least one span.

        actor/nature/condition_text/cross_references/disposition/
        disposition_reason are content, same category as title/description --
        see migrations/2026-09-09_add_requirement_disposition_fields.sql.
        All optional (default "") so existing callers that predate the
        OBL/COND/REG/DEF/INFO disposition work keep working unchanged.
        found_by (CHG-035 element 6): where the requirement first came from when not the extraction ("gap check",
        "review", "client feedback"); set once, on insert, in the same transaction."""
        requirement_type_id = (self.get_requirement_type_id(requirement_type_name)
                               if requirement_type_name else None)
        source_refs_json = json.dumps(source_refs, ensure_ascii=False) if source_refs else None
        cross_refs_json = (json.dumps(cross_references, ensure_ascii=False)
                           if cross_references else None)
        # Widths are the live Requirement columns (nvarchar); see _fit_column.
        what = f"Requirement {ref_key!r}"
        title = _fit_column(title, 500, f"{what} title")
        source_reference = _fit_column(source_reference, 500, f"{what} source_reference")
        actor = _fit_column(actor, 500, f"{what} actor")
        nature = _fit_column(nature, 50, f"{what} nature")
        disposition = _fit_column(disposition, 10, f"{what} disposition")
        disposition_reason = _fit_column(disposition_reason, 1000, f"{what} disposition_reason")
        # created_on is SET HERE, not left to a column default. Measured
        # 2026-10-18: prod's Requirement/Activity were re-created on 2026-09-23
        # (span-table deployment) with created_on NOT NULL and NO default, so
        # every insert failed with "Cannot insert the value NULL into column
        # 'created_on'" -- same failure, same fix as regulations.created_at in
        # _insert_regulation.
        req_query = """
            INSERT INTO uc15.Requirement
                (regulation_id, ref_key, title, description, source_reference,
                 source_refs, requirement_type_id, actor, nature, condition_text,
                 cross_references, disposition, disposition_reason, created_on)
            OUTPUT INSERTED.requirement_id
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, SYSDATETIME())
        """
        span_query = """
            INSERT INTO uc15.RequirementSpan (requirement_id, introduced_in_version_id)
            VALUES (?, ?)
        """
        try:
            with self._get_conn() as conn:
                cursor = conn.cursor()
                cursor.execute(req_query, (
                    regulation_id, ref_key, title, description, source_reference,
                    source_refs_json, requirement_type_id,
                    actor or None, nature or None, condition_text or None,
                    cross_refs_json, disposition or None, disposition_reason or None,
                ))
                requirement_id = int(cursor.fetchone()[0])
                cursor.execute(span_query, (requirement_id, version_id))
                if found_by:
                    cursor.execute("UPDATE uc15.Requirement SET found_by = ? WHERE requirement_id = ?",
                                   (_fit_column(found_by, 30, f"{what} found_by"), requirement_id))
                conn.commit()
                return requirement_id
        except Exception as e:
            logger.error(f"Failed to insert requirement {ref_key!r}: {e}")
            raise

    def open_requirement_span(self, requirement_id: int, version_id: int) -> None:
        """Resurrected content: the Requirement row already exists (its
        ref_key matched something in get_all_requirements_for_regulation), so
        only a new span is needed -- no content write, no risk of colliding
        with the ref_key UNIQUE constraint on the row that's still there from
        its earlier, now-closed span."""
        try:
            with self._get_conn() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO uc15.RequirementSpan (requirement_id, introduced_in_version_id) "
                    "VALUES (?, ?)",
                    (requirement_id, version_id))
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to open span for requirement {requirement_id}: {e}")
            raise

    def update_requirement_ref_key(self, requirement_id: int, ref_key: str) -> None:
        """Gives a stored requirement its new-scheme ref_key, keeping its id,
        content and spans (CHG-017's conversion, done by the sync)."""
        try:
            with self._get_conn() as conn:
                cursor = conn.cursor()
                cursor.execute("UPDATE uc15.Requirement SET ref_key = ? WHERE requirement_id = ?",
                               (ref_key, requirement_id))
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to re-key requirement {requirement_id} to {ref_key!r}: {e}")
            raise

    def mark_requirement_superseded(self, requirement_id: int, version_id: int) -> None:
        """Closes the ONE open span for this requirement --
        UQ_RequirementSpan_OneOpenSpan guarantees there is at most one row
        this can ever match."""
        try:
            with self._get_conn() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "UPDATE uc15.RequirementSpan SET superseded_in_version_id = ? "
                    "WHERE requirement_id = ? AND superseded_in_version_id IS NULL",
                    (version_id, requirement_id))
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to mark requirement {requirement_id} superseded: {e}")
            raise

    def get_all_activities_for_requirement(self, requirement_id: int) -> Dict[str, int]:
        """{ref_key: activity_id} for EVERY activity this requirement has ever
        had, active or not -- the Activity-level equivalent of
        get_all_requirements_for_regulation, used the same way (resurrection
        vs brand-new)."""
        try:
            with self._get_conn() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT ref_key, activity_id FROM uc15.Activity WHERE requirement_id = ?",
                    (requirement_id,))
                return {row[0]: row[1] for row in cursor.fetchall()}
        except Exception as e:
            logger.error(f"Failed to fetch all activities for requirement "
                        f"{requirement_id}: {e}")
            raise

    def get_current_activities_for_requirement(self, requirement_id: int) -> Dict[str, int]:
        """{ref_key: activity_id} for open-span activities under this
        requirement -- the Activity-level equivalent of
        get_current_requirements, used by the sync diff to decide "unchanged"
        vs "needs a write" for one requirement's activities."""
        try:
            with self._get_conn() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT a.ref_key, a.activity_id "
                    "FROM uc15.Activity a "
                    "JOIN uc15.ActivitySpan s ON s.activity_id = a.activity_id "
                    "WHERE a.requirement_id = ? AND s.superseded_in_version_id IS NULL",
                    (requirement_id,))
                return {row[0]: row[1] for row in cursor.fetchall()}
        except Exception as e:
            logger.error(f"Failed to fetch current activities for requirement "
                        f"{requirement_id}: {e}")
            raise

    def get_activities_for_requirement(self, requirement_id: int) -> List[int]:
        """OPEN activity_ids under one requirement -- for cascading supersede
        when the requirement itself becomes superseded."""
        try:
            with self._get_conn() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT a.activity_id "
                    "FROM uc15.Activity a "
                    "JOIN uc15.ActivitySpan s ON s.activity_id = a.activity_id "
                    "WHERE a.requirement_id = ? AND s.superseded_in_version_id IS NULL",
                    (requirement_id,))
                return [row[0] for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Failed to fetch activities for requirement {requirement_id}: {e}")
            raise

    def insert_activity(self, requirement_id: int, version_id: int, ref_key: str,
                        title: str, description: str, suggested_department: str,
                        frequency: str, frequency_type: Optional[str], priority: str,
                        evidence_expected: list, suggested_activity_type: str = "") -> int:
        """Same split as insert_requirement: an Activity row (permanent) plus
        its first ActivitySpan, in one transaction.

        suggested_department / suggested_activity_type are plain free text --
        no FK, no lookup-table matching. See migrations/
        2026-09-14_drop_activity_type_fk.sql and processor/activity_analyzer.py's
        module docstring for why: the model suggests both itself, and neither
        is sent to it as a controlled list any more."""
        evidence_text = "; ".join(evidence_expected) if evidence_expected else None
        # Widths are the live Activity columns (nvarchar); see _fit_column.
        what = f"Activity {ref_key!r}"
        title = _fit_column(title, 500, f"{what} title")
        suggested_department = _fit_column(suggested_department, 255, f"{what} suggested_department")
        frequency = _fit_column(frequency, 500, f"{what} frequency")
        frequency_type = _fit_column(frequency_type, 20, f"{what} frequency_type")
        priority = _fit_column(priority, 50, f"{what} priority")
        suggested_activity_type = _fit_column(suggested_activity_type, 200,
                                              f"{what} suggested_activity_type")
        act_query = """
            INSERT INTO uc15.Activity
                (requirement_id, ref_key, title, description, suggested_department, frequency,
                 frequency_type, priority, evidence_expected, suggested_activity_type, created_on)
            OUTPUT INSERTED.activity_id
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, SYSDATETIME())
        """
        span_query = """
            INSERT INTO uc15.ActivitySpan (activity_id, introduced_in_version_id)
            VALUES (?, ?)
        """
        try:
            with self._get_conn() as conn:
                cursor = conn.cursor()
                cursor.execute(act_query, (
                    requirement_id, ref_key, title, description, suggested_department, frequency,
                    frequency_type, priority, evidence_text, suggested_activity_type,
                ))
                activity_id = int(cursor.fetchone()[0])
                cursor.execute(span_query, (activity_id, version_id))
                conn.commit()
                return activity_id
        except Exception as e:
            logger.error(f"Failed to insert activity {ref_key!r}: {e}")
            raise

    def open_activity_span(self, activity_id: int, version_id: int) -> None:
        """Resurrected activity -- same reasoning as open_requirement_span."""
        try:
            with self._get_conn() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO uc15.ActivitySpan (activity_id, introduced_in_version_id) "
                    "VALUES (?, ?)",
                    (activity_id, version_id))
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to open span for activity {activity_id}: {e}")
            raise

    def mark_activity_superseded(self, activity_id: int, version_id: int) -> None:
        """Closes the ONE open span for this activity --
        UQ_ActivitySpan_OneOpenSpan guarantees there is at most one row this
        can ever match."""
        try:
            with self._get_conn() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "UPDATE uc15.ActivitySpan SET superseded_in_version_id = ? "
                    "WHERE activity_id = ? AND superseded_in_version_id IS NULL",
                    (version_id, activity_id))
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to mark activity {activity_id} superseded: {e}")
            raise

    # ================================================================== #
    #  REVIEW FLAGS (CHG-035 element 4): UC-15 only adds; people clear     #
    # ================================================================== #

    def _add_review_reasons(self, table: str, key: str, row_id: int, reasons: List[str]) -> bool:
        """Merges `reasons` into the row's review_reasons (a JSON list), keeping every reason it has; True if the
        row changed. Never removes one: clearing is a person's, in UC-2's app."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT review_reasons FROM {table} WHERE {key} = ?", (row_id,))
            row = cursor.fetchone()
            have = json.loads(row[0]) if row and row[0] else []
            merged = list(dict.fromkeys(have + [r for r in reasons if r]))
            if merged == have:
                return False
            cursor.execute(f"UPDATE {table} SET review_reasons = ? WHERE {key} = ?",
                           (json.dumps(merged, ensure_ascii=False), row_id))
            conn.commit()
            return True

    def add_requirement_review_reasons(self, requirement_id: int, reasons: List[str]) -> bool:
        return self._add_review_reasons("uc15.Requirement", "requirement_id", requirement_id, reasons)

    def add_activity_review_reasons(self, activity_id: int, reasons: List[str]) -> bool:
        return self._add_review_reasons("uc15.Activity", "activity_id", activity_id, reasons)

    def raise_review_flag(self, regulation_id: int, version_id: int, document: str, section: str,
                          check_name: str, detail: str) -> bool:
        """A section-level flag, unless one is already open for that section and check (the table allows one open
        flag per section and check). True if raised. A cleared flag found again is raised anew."""
        document = _fit_column(document or "main_body", 200, "RegulationReviewFlag.document")
        section = _fit_column(section or "", 500, "RegulationReviewFlag.section")
        check_name = _fit_column(check_name, 50, "RegulationReviewFlag.check_name")
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO uc15.RegulationReviewFlag (regulation_id, version_id, document, section, check_name, detail) "
                "SELECT ?, ?, ?, ?, ?, ? WHERE NOT EXISTS (SELECT 1 FROM uc15.RegulationReviewFlag WHERE "
                "regulation_id = ? AND document = ? AND section = ? AND check_name = ? AND cleared_at IS NULL)",
                (regulation_id, version_id, document, section, check_name, detail,
                 regulation_id, document, section, check_name))
            raised = cursor.rowcount == 1
            conn.commit()
            return raised

    # ================================================================== #
    #  SENTENCES WITHOUT A REQUIREMENT (CHG-035 element 5, OI-33)          #
    # ================================================================== #

    def get_sentences_without_requirement(self, regulation_id: int) -> set:
        """The sentence keys recorded as legitimately giving no requirement for this regulation."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT sentence_key FROM uc15.SentenceWithoutRequirement WHERE regulation_id = ?",
                           (regulation_id,))
            return {row[0].strip() for row in cursor.fetchall()}

    def record_sentence_without_requirement(self, regulation_id: int, version_id: int, sentence_key: str,
                                            reason: str) -> bool:
        """Records it unless already recorded (one row per regulation and sentence key). True if recorded."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO uc15.SentenceWithoutRequirement (regulation_id, version_id, sentence_key, reason) "
                "SELECT ?, ?, ?, ? WHERE NOT EXISTS (SELECT 1 FROM uc15.SentenceWithoutRequirement "
                "WHERE regulation_id = ? AND sentence_key = ?)",
                (regulation_id, version_id, sentence_key, _fit_column(reason, 300, "reason"),
                 regulation_id, sentence_key))
            recorded = cursor.rowcount == 1
            conn.commit()
            return recorded

    # ================================================================== #
    #  CLIENT CORRECTIONS (CHG-030, CHG-035 element 7; a prototype)        #
    # ================================================================== #

    _FEEDBACK_COLUMNS = ("feedback_id", "regulation_id", "ref_key", "client", "person", "kind", "value", "comment",
                         "comment_flag", "status", "scope", "received_at", "reviewed_by", "reviewed_at")

    def insert_feedback(self, regulation_id: int, ref_key: Optional[str], client: str, person: str, kind: str,
                        value: str, comment: Optional[str], comment_flag: Optional[str] = None) -> int:
        """A received finding, scope client. Returns its feedback_id."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO uc15.RequirementFeedback (regulation_id, ref_key, client, person, kind, value, comment, "
                "comment_flag) OUTPUT INSERTED.feedback_id VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (regulation_id, ref_key, _fit_column(client, 200, "client"), _fit_column(person, 200, "person"),
                 kind, value, _fit_column(comment, 1000, "comment"), _fit_column(comment_flag, 400, "comment_flag")))
            feedback_id = int(cursor.fetchone()[0])
            conn.commit()
            return feedback_id

    def _feedback(self, where: str, params: tuple) -> List[dict]:
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT {', '.join(self._FEEDBACK_COLUMNS)} FROM uc15.RequirementFeedback WHERE {where} "
                           "ORDER BY feedback_id", params)
            return [dict(zip(self._FEEDBACK_COLUMNS, row)) for row in cursor.fetchall()]

    def get_client_feedback(self, regulation_id: int, client: str) -> List[dict]:
        """A client's own findings for a regulation that aren't rejected (received or accepted for that client)."""
        return self._feedback("regulation_id = ? AND client = ? AND scope = 'client' AND status <> 'rejected'",
                              (regulation_id, client))

    def list_feedback(self, status: str, regulation_id: Optional[int] = None, limit: int = 500) -> List[dict]:
        """Corrections with this status (received / accepted / rejected), oldest first; one regulation's, or all."""
        where, params = "status = ?", [status]
        if regulation_id is not None:
            where, params = where + " AND regulation_id = ?", params + [regulation_id]
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT TOP (?) {', '.join(self._FEEDBACK_COLUMNS)} FROM uc15.RequirementFeedback "
                           f"WHERE {where} ORDER BY feedback_id", [limit] + params)
            return [dict(zip(self._FEEDBACK_COLUMNS, row)) for row in cursor.fetchall()]

    def get_general_feedback(self, regulation_id: int) -> List[dict]:
        """Findings a reviewer accepted as general: they change the shared register."""
        return self._feedback("regulation_id = ? AND scope = 'general' AND status = 'accepted'", (regulation_id,))

    def review_feedback(self, feedback_id: int, status: str, scope: str, reviewer: str) -> bool:
        """A reviewer's decision: status accepted / rejected, scope client / general. True if the row exists."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE uc15.RequirementFeedback SET status = ?, scope = ?, reviewed_by = ?, "
                           "reviewed_at = SYSDATETIME() WHERE feedback_id = ?",
                           (status, scope, _fit_column(reviewer, 200, "reviewed_by"), feedback_id))
            found = cursor.rowcount == 1
            conn.commit()
            return found

    def update_requirement_labels(self, requirement_id: int, disposition: str, nature: str,
                                  requirement_type_name: str, disposition_reason: str) -> None:
        """An accepted general correction to a stored, unchanged requirement's labels (a save never rewrites an
        unchanged row otherwise)."""
        type_id = self.get_requirement_type_id(requirement_type_name) if requirement_type_name else None
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE uc15.Requirement SET disposition = ?, nature = ?, requirement_type_id = COALESCE(?, requirement_type_id), "
                "disposition_reason = ?, updated_on = SYSDATETIME() WHERE requirement_id = ?",
                (disposition or None, nature or None, type_id,
                 _fit_column(disposition_reason, 1000, "disposition_reason") or None, requirement_id))
            conn.commit()

    def get_requirement_labels(self, requirement_ids: List[int]) -> Dict[int, dict]:
        """{requirement_id: {disposition, requirement_type, pending_labels}} (CHG-034)."""
        out: Dict[int, dict] = {}
        with self._get_conn() as conn:
            cursor = conn.cursor()
            for i in range(0, len(requirement_ids), 500):
                chunk = requirement_ids[i:i + 500]
                cursor.execute(
                    "SELECT r.requirement_id, r.disposition, t.name, r.pending_labels FROM uc15.Requirement r "
                    "LEFT JOIN uc15.RequirementType t ON t.requirement_type_id = r.requirement_type_id WHERE r.requirement_id IN (%s)"
                    % ",".join("?" * len(chunk)), tuple(chunk))
                out.update({row[0]: {"disposition": row[1] or "", "requirement_type": row[2] or "",
                                     "pending_labels": row[3]} for row in cursor.fetchall()})
        return out

    def set_pending_labels(self, requirement_id: int, pending: Optional[str]) -> None:
        """The label a run proposed (JSON), or None to clear it (CHG-034)."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE uc15.Requirement SET pending_labels = ? WHERE requirement_id = ?",
                           (_fit_column(pending, 400, "pending_labels"), requirement_id))
            conn.commit()

    def update_activity_fields(self, activity_id: int, frequency_type: Optional[str], priority: Optional[str]) -> None:
        """An accepted general correction to a stored activity's frequency type or priority."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE uc15.Activity SET frequency_type = COALESCE(?, frequency_type), "
                           "priority = COALESCE(?, priority), updated_on = SYSDATETIME() WHERE activity_id = ?",
                           (frequency_type, priority, activity_id))
            conn.commit()

    def get_example_feedback(self, regulation_id: int, limit: int = 40) -> List[dict]:
        """Accepted general corrections with the corrected requirement's statement (CHG-031): this regulation's first,
        then the most recently reviewed from others."""
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT TOP (?) f.feedback_id, f.regulation_id, f.kind, f.value, r.description "
                "FROM uc15.RequirementFeedback f LEFT JOIN uc15.Requirement r ON r.ref_key = f.ref_key "
                "WHERE f.scope = 'general' AND f.status = 'accepted' "
                "ORDER BY CASE WHEN f.regulation_id = ? THEN 0 ELSE 1 END, f.reviewed_at DESC",
                (limit, regulation_id))
            return [{"feedback_id": row[0], "regulation_id": row[1], "kind": row[2], "value": row[3],
                     "statement": row[4]} for row in cursor.fetchall()]

    def get_requirement_descriptions(self, requirement_ids: List[int]) -> Dict[int, str]:
        """{requirement_id: description} (OI-56: matching legacy rows by wording)."""
        out: Dict[int, str] = {}
        with self._get_conn() as conn:
            cursor = conn.cursor()
            for i in range(0, len(requirement_ids), 500):
                chunk = requirement_ids[i:i + 500]
                cursor.execute("SELECT requirement_id, description FROM uc15.Requirement WHERE requirement_id IN (%s)"
                               % ",".join("?" * len(chunk)), tuple(chunk))
                out.update({row[0]: row[1] or "" for row in cursor.fetchall()})
        return out

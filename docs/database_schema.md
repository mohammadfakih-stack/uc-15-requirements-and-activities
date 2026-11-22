# UC-15 database schema (read from the database, 2026-11-20)

The tables UC-15 uses live in UC-2's SQL Server database. Their definitions were never committed: four migrations
are referenced in UC-2's code but exist nowhere. This file and the generated DDL replace them. They were read from the
database catalogue with SELECTs only (read-only connection; no writes).

- **Generated DDL:** `storage/schema.sql` (CREATE TABLE, indexes, checks, foreign keys), in dependency order.
- **To refresh:** `python storage/read_schema.py . <out folder>` (reads `.env`; read-only connection) writes
  `schema.sql` and a full catalogue dump `schema.json` to the folder.
- **Server:** SQL Server 2022 (16.0), collation `SQL_Latin1_General_CP1_CI_AS`. All text columns are `nvarchar`, so
  Arabic is stored as is.
- Every table was created 2026-09-23 10:49 (the database was set up or restored then), and the UC-15 tables were last
  changed 2026-10-18. There's no migration log table, so the history before that can't be read.

## The tables

| Table | Rows | Owner | What it holds |
|---|---|---|---|
| `Requirement` | 1,029 | UC-15 | One requirement per row; `ref_key` unique |
| `RequirementSpan` | 1,029 | UC-15 | Which regulation versions a requirement was current in |
| `Activity` | 670 | UC-15 | Activities under a requirement; `ref_key` unique |
| `ActivitySpan` | 670 | UC-15 | The same, for activities |
| `RequirementType` | 14 | UC-15 reads | The controlled list of requirement types |
| `llm_settings` | 1 | UC-15 | The saved model name |
| `llm_usage` | 89 | UC-15 | One row per model call: tokens, cost, step |
| `regulations` | — | UC-2 | The regulation UC-15's requirements point to |
| `regulation_versions` | — | UC-2 | Versions of a regulation (`content_text`, `content_html`); spans point here |
| `RequirementCategory` | 0 | unused | Referenced by `Requirement`, but empty and never written |
| `Department` | 14 | unused | Lookup list; nothing links to it |
| `ActivityType` | 8 | unused | Lookup list; nothing links to it |

## Keys and rules the database enforces

- **Foreign keys** (none cascades; a parent can't be deleted while children exist):
  - `Requirement` → `regulations`, `RequirementType`, `RequirementCategory`;
  - `Activity` → `Requirement`;
  - each span table → its requirement or activity, and → `regulation_versions` twice (introduced in, superseded in).
- **One open span:** `UQ_RequirementSpan_OneOpenSpan` and `UQ_ActivitySpan_OneOpenSpan`, unique filtered indexes, allow
  only one span with no `superseded_in_version_id` per requirement or activity.
- **Check constraints:**
  - `Requirement.nature`: mandatory, prohibition, conditional, discretionary, definition, informational;
  - `Requirement.disposition`: OBL, COND, REG, DEF, INFO;
  - `Activity.frequency_type`: One-Time, Recurring, Event-Driven.
- **Indexes:** `Requirement (regulation_id)` and `(regulation_id, disposition)`; each span table on its parent id.
- No triggers.

## What the four missing migrations did, as the database shows it

| Migration (never committed) | What's in the database |
|---|---|
| `2026-09-08_requirement_activity_spans.sql` | The two span tables, their foreign keys and the one-open-span indexes |
| `2026-09-09_add_requirement_disposition_fields.sql` | `Requirement.disposition` and `disposition_reason`, with the check |
| `2026-09-14_drop_activity_type_fk.sql` | `Activity` has free-text `suggested_activity_type` and `suggested_department`, no foreign key. A business decision (2026-09-14, recorded in `processor/activity_analyzer.py`): the model suggests both freely |
| `2026-09-08_add_department_lookup.sql` | A `Department` table (14 names) with nothing pointing to it |

## Checked against UC-15's code

- **Every column the storage code writes exists**, and every width it trims text to (`_fit_column`) equals the
  column's size: title 500, source_reference 500, actor 500, nature 50, disposition 10, disposition_reason 1000,
  suggested_department 255, frequency 500, frequency_type 20, priority 50, suggested_activity_type 200.
- **`llm_settings` and `llm_usage` match** the `CREATE TABLE` in `storage/llm_settings.py`.
- **Not in the database yet:** the 7 per-call columns UC-15 adds to `llm_usage` on its first run with storage on
  (`model_name`, `provider_name`, `seconds`, `attempts`, `finish_reason`, `input_sha256`, `output_sha256`). Adding them
  needs ALTER, which the login doesn't have. They are added on the first run once the login has ALTER rights (see the README).

## Quirks (no action needed now)

- **Department and type lists don't match the data.** 208 of 670 activities name a department in `Department`, and 65
  of 670 name a type in `ActivityType`. This is expected, since the lists are no longer used, but anyone reporting by
  department should know.
- **`RequirementCategory` is empty**, and `Requirement.requirement_category_id` is never set.
- **Columns UC-15 never writes:** `status` and `updated_on` on `Requirement` and `Activity`, and
  `Activity.suggested_deadline`.
- **`llm_usage.regulation_id` is `int`** while `regulations.id` is `bigint`, with no foreign key. It only matters past
  2.1 billion regulations.
- **Constraint names are system-generated** for the primary keys (e.g. `PK__Requirem__2A73C1AD866DC914`). Rebuilding
  from `schema.sql` keeps them; a fresh database could use clearer names.

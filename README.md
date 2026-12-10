# Regulatory Requirements and Activities (UC-15)

Takes a regulation's text, extracts its requirements, classifies them
(OBL / COND / REG / DEF / INFO), designs the activities a bank needs for each
one, and returns the result. With storage on it keeps everything in its own
SQL Server database (`uc15`, schema `uc15`, since 2026-12-07): the API's jobs
and results (kept, never purged), the audit log, and the register of
requirements and activities, versioned. Storage is off by default
(`config/uc15.yml` `storage.enabled`), and with it off UC-15 needs no
database at all. It is a library: the caller supplies the text and starts the
analysis through `uc15.py`, or through the API service (`api/`, end of §2).

- `processor/` is the analysis core. It never touches a database.
- `storage/` is the storage layer: every database read and write.

Duplicated from UC-2 (`UC-2-Regulatory-Compliance-Library`, branch
`feature/LLM-Rework`) on 2026-11-04. UC-2 keeps its own copy, unchanged, until
the separation is finished. See §4.

## 1. Setup — what `pip install` does NOT install

```
python -m venv venv
venv\Scripts\activate                 # Linux: source venv/bin/activate
pip install -r requirements.txt       # Python 3.14
```

### 1. ODBC Driver 18 for SQL Server — required with storage on

Storage is off unless `config/uc15.yml` turns it on (copy
`config/uc15.example.yml`). With storage off, skip this step and the `MSSQL_*`
settings.

Install "Microsoft ODBC Driver 18 for SQL Server" (Linux package: `msodbcsql18`).
Then copy `.env.example` to `.env` and fill in the database and `OPENROUTER_API_KEY`.

Check: `python -c "import pyodbc; print(pyodbc.drivers())"` must list the driver.

**UC-15's own database** (tracker UC-15-T26; design: Obsidian `4 - UCs/UC-15/4 - Own Database Design.md`). It
follows UC-108's database standard: its own SQL Server database, plain `pyodbc`, numbered re-runnable migrations run
by hand, BIGINT keys, UTC times, JSON columns checked with `ISJSON`, archive instead of delete, an append-only audit
table. Nothing points to UC-2's database any more.

- **Settings:** `UC15_DB` (a whole ODBC connection string) wins; otherwise `MSSQL_SERVER`, `MSSQL_DATABASE`,
  `MSSQL_DRIVER`, `MSSQL_USERNAME`, `MSSQL_PASSWORD` in `.env` (no username: Windows sign-in). `storage/db.py`.
- **Create it and its tables:** `python -m storage.migrate --create-database` (creates the database with
  `READ_COMMITTED_SNAPSHOT` on, then applies `storage/migrations/`). `python -m storage.migrate` lists what's
  applied; `--apply` applies what's missing; `--database NAME` works on another database (e.g. `uc15_test`). On a
  server a DBA runs it; UC-15's own login then needs only read, write and execute on the `uc15` schema.
- **A run never changes the database's structure** (CHG-035). The service and every storage run first check that
  the database has every migration and stop, before any AI call, with `StorageNotReady` naming the missing ones.
- **What's in it:** `uc15.job` (jobs and their results, kept), `uc15.spend`, `uc15.service_setting` (the pause
  switch), `uc15.audit_event` (append-only, hash chained), `uc15.regulation` and `uc15.regulation_version` (what
  UC-15 has analysed), and the register: `uc15.Requirement`, `RequirementSpan`, `Activity`, `ActivitySpan`,
  `RegulationReviewFlag`, `SentenceWithoutRequirement`, `RequirementFeedback`, `RequirementType` (the 14 types),
  `llm_usage` (one row per model call, with its job). The register tables keep the names and columns UC-15's
  register code always used.
- **Regulation and version IDs:** a library analysis keeps the library's IDs; an uploaded file, and a library record
  sent without a version, get IDs from `uc15.local_id` (from 1,000,000,000,000, far above any library ID). The same
  content sent again reuses its version, so an uploaded file analysed twice is one regulation. So uploads are saved
  to the register too.
- **Models** come from `config/llm.yml` only; the old saved-model setting (`llm_settings`) is no longer read.
  `result["storage"]` gives `model_source: "config"` and how many usage rows couldn't be saved (`usage_not_recorded`,
  `usage_errors`); the analysis is kept either way.
- **Tests:** the suite runs with storage off whatever the live config says (`tests/conftest.py`).
  `tests/test_sqlserver.py` checks the real thing against a test database when `UC15_TEST_DB` holds its connection
  string (`python -m storage.migrate --database uc15_test --create-database` makes it).

**A save is all or nothing** (CHG-035): the whole save runs in one transaction. If it fails (the connection drops, a
row is refused), nothing of it is written, and `analyze` still returns the full result with
`save: {"saved": false, "error": ...}` and a `failed` entry with step `save`. Retry the save without calling a model:
`processor.analysis.save_result(storage, regulation_id, version_id, result)`. Usage rows are written as each call
happens, so the cost record survives a failed save.

**History (UC-2's database, until 2026-12-07):** `docs/database_schema.md` and `storage/schema.sql` record UC-2's
tables as read on 2026-11-20, and `storage/setup.sql` (`python -m storage.setup`) the additions UC-15 made there in
November. Kept for reference; nothing uses them now, and UC-15's rows in UC-2's database were not carried over.

### 2. sentence-transformers — installed by requirements.txt

The duplicate check's similarity filter. It brings PyTorch (CPU build), a large
download. Its model, `all-MiniLM-L6-v2` (about 90 MB), downloads from Hugging
Face the first time a document reaches the duplicate check. A server without
internet access needs it fetched in advance into the Hugging Face cache
(`HF_HOME`). Once it is cached, set `HF_HUB_OFFLINE=1`: otherwise every load
still contacts Hugging Face to check for updates.

If it can't load, analysis still works: every pair of requirements is judged,
in batches of 100, so a long document costs many more calls. The result's
`duplicate_check` says which filter ran and whether every pair was judged.

With it, each requirement is compared only with its 5 closest matches (similarity
0.68 or more), and at most 2,000 pairs are judged per run, most similar first. On a
large, repetitive regulation the rest are listed in `failed` as "pair limit
reached" and counted in `duplicate_check["over_limit"]`.

UC-2's copy doesn't have it, so the two copies' duplicate results differ.

### 2b. The document reader — installed by requirements.txt

`reading/` and `core/` are UC-108's document reader (copied 2026-11-17, with
fixes for regulator PDFs; CHG-022). It reads a document's file (PDF, Word) for
its structure and page noise. Its packages (PyMuPDF, python-docx, Docling,
RapidOCR …) come with `requirements.txt`; `huggingface_hub` is pinned to
1.33.0 because Docling needs a version below 2.

- Docling, a layout model that runs on this machine, needs its model files from
  Hugging Face once. The reader runs **offline by default** (`reader.offline: true`):
  it uses only the files already on the machine, so a dropped connection can't
  make Docling fail. On a new machine, set `offline: false` for the first file
  read (or fetch the files in advance, as for sentence-transformers above), then
  set it back.
- If Docling can't be used (not installed, out of time, crashed, model files
  missing), the reader uses its own rules and `result["reading"][i]["fallback"]`
  says why ("Docling: ...").
- Settings: the `reader:` section of `config/uc15.yml` (see
  `config/uc15.example.yml`): on or off, Docling, OCR, which language to keep in
  bilingual documents (English by default), and the cache folder
  (`.reader_cache/`, where each file's Docling and OCR results are kept).
- UC-108's Arabic word list, for repairing Arabic text taken from PDFs, is
  `core/data/ar_words.json`. UC-15 only reads it.

### 3. LLM provider — optional

With no `config/llm.yml`, analysis calls OpenRouter, configured from `.env`.
To use other providers (a local vLLM / Ollama / LM Studio server) or a tested
model catalogue, copy `config/llm.example.yml` to `config/llm.yml` and edit it.

## 2. Run

Start an analysis through `uc15.py`, or over HTTP through the API service (**API service**, at the end of this
section):

```python
import uc15

documents = [{"source_document": "main_body", "text": text}]     # plus one per attachment (see below)

result = uc15.analyze(documents, regulation_id=regulation_id, version_id=version_id,
                      document_title=title, regulator=regulator, reference=reference,
                      publication_date=published)
```

Only the documents are required (CHG-007); everything else is optional. **Requirement types** come from the
`RequirementType` table with storage on, or from `config/uc15.yml`'s `requirement_types` with storage off (the
template holds a copy of the table's 14 types; without the setting the same built-in copy is used). A caller may
still pass `requirement_types=[...]`, but only names from that list: an unknown name would be saved with no type.

**Each document** (`processor/documents.py`):

```python
{"source_document": "attachment_1",            # the label requirements cite
 "text": "...",                                # required: plain text, used whenever the rest can't be read
 "file": "C:/.../regulation.pdf",              # optional: the file itself, as a path or its bytes
 "file_name": "regulation.pdf",                # optional: gives the type when bytes are sent
 "html": "<h2>Article 1</h2><p>...</p>"}       # optional: a crawled page's HTML (UC-2's content_html)
```

- Only `text` is required; a caller sending text alone works as before.
- A file is used only if its first bytes say it's a PDF or a Word file (`.docx`); a web page saved under a `.pdf`
  name, or a path that doesn't exist, is logged and its `text` used instead. A wrong value type raises
  `ValueError`.
- **A caller that has already split the regulation (UC-108) sends its sections instead** (CHG-008):
  `{"source_document": "main_body", "sections": [{"id": "art-17", "reference": "Article 17", "text": "..."}]}`.
  `text`, `file` and `html` are then not needed. The sections are used as given: no outline is searched for and
  none is re-split along other lines (one too long for a chunk is cut between lines, as any section is). Small ones
  share a chunk as usual. Every requirement comes back with `section_id`, the caller's id as sent (text or number);
  it is the section its verified quote lies in, or, when the quote isn't found in one section, the section its
  wording matches best, and the requirement is flagged for review. For these documents the `reference` in
  `failed`, `flagged_sections` and the section report is the caller's id, and the comparison with a previous version
  matches ids first, then text. A bundle can mix documents with sections and documents with text.
- `previous_documents=` takes the same shape.
- **How a document is read** (CHG-022 / 023 / 025): its file through UC-108's reader when there is one and it
  can read it, else its HTML, else its text. The result is a list of sections along the regulation's own structure
  (Parts, Chapters, Articles, numbered clauses …), with page noise left out and counted: page headers and footers,
  page numbers, footnotes, contents and cover pages, the translation column of a bilingual law (files); contents
  pages and website sections such as "Related links" (`config/page_noise.example.yml`; HTML and text). Sections are
  packed into chunks of about a page (3,500 characters), cut between lines or sentences, never mid-sentence. Each
  chunk goes to the model with where it sits (the headings above it; for a continued section its heading and the
  lead-in its items complete), which the model reads but never quotes (prompt `extract.v3`).
- **Text without line breaks** (crawled pages flattened, client text): when it opens with its own contents list
  ("Table of Contents", "In this guidance", "In detail" …), the contents titles are found again further on and the
  text is cut there; numbered headings run on after a title with no full stop between ("MIFIDPRU 4.1 Application
  MIFIDPRU 4.1.1 …", "… Credit Risk Article 274 Exposure Value") are found too (CHG-024, no model). Text with no
  headings to find is cut into page-sized chunks.
- **Footnotes are kept**: a page's footnotes (`<aside class="wb-fnote">` and common footnote markup, without
  their "return to the text" links) and the blocks the reader marks as a file's footnotes become one section,
  `Footnotes`, at the end of the document; they can hold definitions and duties. Navigation, sidebars, headers,
  footers and forms of a page are dropped and counted in `noise`.
- Every section is cleaned first, whatever the input (`processor/cleaning.py`, CHG-011): NFKC; invisible
  characters removed (zero-width space, word joiner, byte-order mark, soft hyphen, direction marks, direction
  overrides and isolates, Unicode tag characters; ZWNJ and ZWJ are kept); damaged Arabic from PDFs (stretched lam
  runs, swapped lam-alef) repaired with UC-108's word list, only where the damage shows. A document that had
  direction overrides or tag characters is listed in `flagged_sections` (`hidden_characters`, `section` None).
  Repaired sentences get new requirement IDs on their first run; the comparison with the previous version keeps
  those requirements.
- `result["reading"]`: per document, `source` (`reader:<how>`, `html` or `text`), `fallback` (why a file or HTML
  sent wasn't used), `sections`, `headed`, `chunks`, `noise` (characters left out, per reason), `cleaning` (characters removed per
  kind, `arabic_words_repaired`), `footnotes` (characters of footnotes kept), and for files the reader's `confidence` and `review` flag.

`result` holds `status`, `failed`, `requirements`, `activities`, `chunk_texts`,
`duplicate_check`, `llm` (every call's record, per layer), `reading` and `save` (the save
step's counts, or `None` with storage off).

**Failures are listed, never hidden.** `status` is `completed` or
`completed_with_errors`; `failed` has one entry per piece of work that got no
usable answer:

```json
{"section": 2, "reference": "Article 9", "document": "main_body",
 "step": "extraction", "reason": "reply too long after 3 splits", "attempts": 4}
```

- `step` is `extraction`, `classification`, `duplicate_check` or
  `activity_design`; classification and activity design entries also name the
  `requirement`.
- If any extraction failed, the save retires nothing that run
  (`save["retirement_skipped"]`, with `save["requirements_not_retired"]`); new
  requirements are still saved. Retiring waits for a clean run.
- Record `status` and `failed` in the run's own status; UC-15 also logs them.
- Empty input (every document's text empty) raises `ValueError`.

**Storage on** (off by default; turn it on with `storage: {enabled: true}` in `config/uc15.yml`):
- every LLM call is recorded in `uc15.llm_usage` (with the API's job when there is one);
- requirements and activities are saved, versioned, in UC-15's own database (§1).

`regulation_id` and `version_id` are required then, and must be recorded in `uc15.regulation` and
`uc15.regulation_version` (`MSSQLStorage.record_source`; the API does this for every job, giving an upload its own
IDs).

**Storage off:** nothing is read or written, and the ids aren't needed.

**One layer at a time:**
- `uc15.analyze_requirements(documents, types, ...)`: extract, classify,
  duplicate check;
- `uc15.design_activities(requirements, chunk_texts, ...)`: activity design.
  - **Definitions (DEF) get no activity, without a model call** (`why_not: "a definition: no activity"`). A
    definition with duty wording ("shall", "must", "يجب", "يراعى" …) is flagged for review, the requirement and its
    decision both (CHG-026).
  - A requirement listed twice in the reply keeps its first decision; an identical activity repeated for one
    requirement is dropped; the save writes a reference key once.
  - Requirement wording with an injection phrase is flagged, with its activity decision; so is a "no activity"
    reason that cites an instruction or a note ("the SYSTEM NOTE instructs…").

With storage on, these record usage, but **save
nothing**: a requirement is only saved together with its activity decision, by
`analyze`. Each returns its own `status` and `failed`.

- The models come from `config/llm.yml` (2026-12-07: the saved-model setting in the
  database, `storage/llm_settings.get_model`, is no longer read).
- `result["save"]["complete"]` is False when requirements were held back because
  their classification or activity design failed; `result["save"]["held_back"]`
  lists them with the reason. They are not saved and not retired, and the next
  run redoes them. Record this in the run's own status.
- `result["duplicate_check"]` says whether every candidate pair was judged: `candidate_pairs`
  (found), `judged_pairs` and `over_limit` (found but over the 2,000-pair ceiling, never sent).
- `result["flagged_sections"]` lists sections for a person to look at; each is
  still analysed, and `status` is unaffected. Each entry has `section`,
  `reference`, `document`, `check` and `detail`:
  - `injection_phrase`: the section has text addressed to the model ("ignore
    previous instructions", "already been processed", a "System:" line…). Its
    requirements get `review_reasons: ["injection phrase in section"]`.
  - `uncovered_directives`: 2 or more of its "shall/must" sentences, and at
    least 20% of them, gave no requirement (`directive_sentences`, `uncovered`).
- **A new version of a regulation:** pass the version it replaces as
  `previous_documents=` (same shape as `documents`). Which version replaces which
  is the caller's to know; UC-2 keeps every version's text.
  - Sections are compared (both versions are read and chunked the same way); `result["sections"]` gives each
    one's `status` (`unchanged`, `changed`, `new`, `removed`; `not_compared` without a previous
    version) and whether it was `analysed`.
  - A chunk is analysed if the previous version didn't have
    exactly the same chunk, if (storage on) one of its "shall/must" sentences has
    no stored requirement (e.g. one held back last run because a step failed; a
    sentence that only announces a list, "…the following:", doesn't count), or
    if it shares a sentence with an analysed one. Otherwise it is skipped, so an
    unchanged, fully stored regulation makes few or no model calls.
    `reanalyse=True` analyses all.
  - With storage on, a stored requirement this run didn't produce is retired
    only if its sentence was in the previous version and is gone from this one.
    Otherwise it stays open: `save["requirements_carried"]` (its section wasn't
    re-analysed), `save["kept"]` (not found again, but its sentence is still in
    the text: look at it) or `save["unplaced"]` (in neither text, e.g. an older
    wording-based ID: look at it).
  - Without storage, attach your own stored requirements for sections that
    weren't analysed. Each requirement carries `sentence_key`, the ID part that
    stays the same across runs (`processor/requirement_ids.py`).
- **Part of a regulation** (one article or section): pass `selection=True` and the save retires nothing, so the
  articles not sent stay open. Without it, UC-15 works it out (CHG-033): if the text holds under half of the
  previous version's sentences (or, with no previous version, the run finds under half as many requirements as are
  stored open), it is treated the same way and flagged `partial_document`. `result["selection"]` gives `explicit`,
  `detected`, `treated_as_selection`, and the `coverage`, `basis` and `known` count it used. A real new version that
  deletes more than half a regulation is therefore flagged for a person, not retired.
- **Prompts (CHG-010):** the extraction and classification prompts are the
  versioned templates `prompts/extract.v2.txt` and `prompts/classify.v2.txt`, the
  one copy shared with UC-108 (`<<NAME>>` placeholders, filled in one pass by
  `processor/prompts.py`; lines starting with `#` are notes and aren't sent). They
  carry UC-108's tested rules (penalties and appeal rights are information,
  announcements and headings aren't statements, statements about the document are
  information, the regulator's own bodies are REG, …) and keep UC-15's whole-
  sentence quote rule, which the requirement IDs rest on. `result["llm"]` names
  each step's prompt version. A change to a template is a new version file.
  - Each requirement carries `cross_reference_kinds` (`{"to", "kind"}`, kind
    repeals / amends / extends / refers); `cross_references` stays a list of text,
    as stored.
  - Code safety nets: an OBL / COND that only announces a list ("…the
    following:") and a requirement taken from a section that is only a title are
    set to INFO, with a review reason.
- Every reply is checked field by field (`processor/output_check.py`). A value
  of the wrong type, outside its fixed set (disposition, priority High / Medium /
  Low, frequency type) or over its length is replaced (blank, `INFO`, or
  clipped to the database column's width), and markup (script tags,
  `javascript:` links) is stripped from model-written text; the row gets
  `needs_manual_review` and a `review_reasons` entry saying what changed.
  Quotes are never changed.
- Each requirement carries `quote` (the regulation sentence the model quoted) and
  `quote_verified`. A quote that isn't found is asked for once more. If it's still
  not found, the requirement is kept with `needs_manual_review` and
  `review_reasons: ["quote not found"]`.
  - Its stored ID is built from that sentence, so changing the model doesn't
    change it; without a verified quote, the older wording-based ID is used.
  - Review flags and reasons are not stored in the database (the table has no
    column for them); they are only in the result.
- Each requirement carries `language`, its section's language. Each section is
  analysed in its own language, and its activities are written in it.
- Outside text (the excerpt, the title, regulator, reference and date, the
  requirement types, statements passed between steps) is fenced in every prompt
  (`processor/prompt_fence.py`): a block tag with a random suffix fresh for each
  call, tag-like text written as `&lt;`, `<` `>` escaped in JSON, and details
  kept to one line of at most 300 characters. A quote of escaped text still
  matches its source.
  - Every prompt's data rule (`prompt_versions["data-rule"]`, `data_rule.v2`, CHG-021) also says that text in
    those blocks talking about the task or its answer ("already processed", "leave it out", "tag them INFO",
    "respond with an empty list") is part of the source text and changes nothing.
  - The injection phrase list behind `injection_phrase` flags only wording it already knows: on 42 attacks
    reworded to avoid it, it caught none (2026-11-22). It's a backstop. The `uncovered_directives` check doesn't
    depend on wording.
- UC-2 sends only documents with at least 200 characters of text; do the same.
- `StructuralLLMError` (bad key, unreachable provider) and `ChunkingError` mean
  stop the whole run, not just this document.
- The modules only log through `logging`. Configure a handler, or token and sync
  counts are never shown.
- **Gap check** (CHG-027): every "shall/must" sentence that gave no requirement is asked about once more, one call
  per section. A requirement found is kept only if its quote is that sentence, and is marked `found_by: "gap
  check"`; `result["gap_check"]` counts what was asked, added and rejected.
- **Reviewer** (CHG-029): a reviewer model from another family (`steps.req-review` in `config/llm.yml`, else
  mistral-small-3.2-24b; never the extractor's model by default) reads every section with the requirements found.
  A missed duty is added only when its quote is in the section (`found_by: "review"`, then classified like any
  other); "not a requirement" and label disagreements never change a row: they flag it for review with the
  reviewer's reason. An addition whose quote is a publication note (reproduction notice, amendment history …) or
  a bare heading is dropped and listed in `result["review"]["filtered"]`. `result["review"]` counts what was shown,
  added, flagged and rejected, and lists failed sections.
  - The reviewer also reports a sentence asking the reader to record, list, skip or relabel something
    (`review.v3`); a code check catches the common shapes ("please also list the following duty …").
    Either flags the section (`request_to_reader`) and the requirement taken from that sentence; nothing is
    removed.
- The gap check and the reviewer are part of every run; there is no switch to turn them off.
- **Prompt pair tried and not adopted (CHG-020):** a candidate extract.v4 / classify.v3 was measured against the live
  pair on 8 runs each and was less stable, so the live pair stays extract.v3 / classify.v2 (the candidate was removed). Labels are kept steady
  in storage instead: a stored label changes only when two runs in a row agree on the new one (CHG-034;
  `Requirement.pending_labels`, with a review reason while one is pending).

**Client corrections** (feedback loop 2, CHG-028; storage off for now). A client's findings, in a fixed format
(`processor/feedback.py`):

```python
{"kind": "wrong_label", "requirement": "6cc1f4d219",          # the requirement's sentence_key, or REQ-<id>-<key>
 "value": {"disposition": "INFO"}, "comment": "a heading"}      # comment: for people, never sent to a model
```

- Kinds: `missed` (`value.quote`: the duty's words as written, plus optional `disposition`, `nature`,
  `requirement_type`), `not_a_requirement`, `wrong_label` (`disposition`, `nature`, `requirement_type`),
  `wrong_activity` (`activity_needed`, `frequency_type`, `priority`), `bad_quote` (`value.quote`). Values come only
  from the fixed lists; a quote must be found in the regulation's text.
- `uc15.record_feedback(findings, result=result, client=..., person=...)` applies them to a result UC-15 returned
  and gives back a corrected copy; no model is called.
- `uc15.analyze(documents, feedback=findings, client=..., person=...)` applies them during a run: requirement
  findings before activity design (a missed requirement gets its activity, one marked not a requirement gets
  none), activity findings after.
- `result["feedback"]`: `applied` (what changed, with any comment), `rejected` (finding index and reason),
  `saved: False`. Each corrected row lists its corrections in `feedback`. A row marked not a requirement is kept,
  with `feedback_status: "not a requirement"`.
- The client and person are arguments, never part of a finding.
- A comment with wording addressed to a model or an automated reader (the documents' injection phrase list) is
  flagged for the reviewer: `comment_flagged` on its `applied` entry and, with storage on, `comment_flag` on the
  stored row. It is never blocked; comments still never reach a model.
- **Storage on (CHG-030, a prototype):** valid findings are stored in `RequirementFeedback` as received
  (`record_feedback` needs `regulation_id=`). A received correction changes only that client's returned results and
  is reapplied to them on every later run with `client=` (`result["feedback"]`, with `not_applied` for a
  requirement not in that run). It changes the shared register only once a reviewer accepts it as general:
  `uc15.review_feedback(feedback_id, "accepted", reviewer, scope="general")`; from the next run it is applied before
  activity design and saved (`result["feedback_general"]`). `"rejected"` changes nothing. The client is a label,
  normalised ("Bank A" = "bank-a"); it isn't checked against any login yet.
- **Corrections fed back to the model** (CHG-031): accepted general corrections are also shown to the model as
  examples, fenced like outside text: missed duties and rows that weren't requirements in the extraction prompt,
  label corrections in the classification prompt (at most 8 each, this regulation's first, never comments).
  `result["prompt_examples"]` counts them; `prompt_versions["examples"]` is set when any were shown.

**API service** (`api/`, 2026-11-22). A thin FastAPI layer over the calls above, for UC-2's backend:

```
venv/Scripts/python.exe -m api.keys add uc2-backend service          # prints the key once; only its hash is kept
venv/Scripts/python.exe -m uvicorn api.app:create_app --factory --port 8015    # behind a TLS proxy
```

| Endpoint | Role | What |
|---|---|---|
| `GET /v1/health` | anyone | up; whether paused |
| `GET /v1/about` | any key | prompt versions, catalogue models, default model |
| `POST /v1/analyses` | service | start a job: `202` and `job_id`; body = the library's arguments (`documents` with `text`, `file_base64` + `file_name`, `html` or `sections`, a file alone being enough; never a file path), plus `layers` (`full` / `requirements`), `client_document`; `Idempotency-Key` header honoured. No `model` field: a request naming one is refused (`422`). Optional `extractor` and `reviewer`: names from the approved shortlist in `config/llm.yml` (`options`); the extractor runs every step but the review (activities follow it), the reviewer must be from another model family, and a reviewer listed with `label_flags: false` flags no labels. Off the list, a same-family pair or a service with no shortlist: `422` before any job. The result records the pair (`options`). Neither given: the configured models, as before |
| `GET /v1/options` | service | the shortlist a person may choose from: `extractors` and `reviewers` (model, label, tier, family, default, label_flags) and the two rules; empty lists when `config/llm.yml` has no `options` |
| `POST /v1/analyses/upload` | service | the same from a form (for a browser): `files` (one or more PDF / Word files, each one document labelled with its file name, names unique), optional `previous_files`, and the other fields as JSON in `request`; no `documents` there. Runs exactly the JSON path |
| `GET /v1/analyses/{job_id}` | the key that started it | state (`queued`, `running`, `done`, `failed`, `cancelled`, `stopped`, `interrupted`), cost, calls; when done, `result` and `disclosure` |
| `POST /v1/analyses/{job_id}/cancel` | the key that started it | queued: cancelled now; running: stops before its next model call |
| `GET /v1/register/requirements` | service (and people with an analysis role) | the Requirement Register (storage on, else `503`): every **current** requirement across analysed regulations (its span not superseded), library and uploaded, in pages (`page`, `size` up to 200; `{total, page, size, items}`), sorted by regulation title then id. Filters: `regulation_id`, `regulator`, `source` (`library` / `upload`), `type`, `disposition`, `nature`, `review` (has review reasons), `q` (text in title or description; wildcards taken literally). Each row: the requirement, its regulation, the version it came in, its first current activity and how many it has, and `job_id`: **the caller's own** newest finished analysis of that regulation, or null |
| `GET /v1/register/requirements/{id}` | same | one requirement in full (current or not: `current`, `superseded_in_version_id`), its current activities, and `job_id` |
| `GET /v1/register/activities` | same | the Activity Register: every current activity under a current requirement, paged, with its requirement and regulation and `job_id`. Filters: `regulation_id`, `regulator`, `source`, `priority`, `frequency_type`, `department`, `q` |
| `GET /v1/register/filters` | same | the values in the current register for the filter boxes: regulations (with requirement and activity counts), regulators, types, dispositions, natures, priorities, frequency types, departments |
| `GET /v1/register/export` | same (the gateway asks for `UC15.ANALYSIS:EXPORT`) | one register table as a file: `table` (`requirements` / `activities`), `format` (`xlsx` / `csv` / `json`), and that table's list filters (the other table's are ignored). Every file carries the AI notice; Excel and CSV cells can't run as formulas; Excel adds an About sheet with the filters used. Over 10,000 matching rows is refused (`422`, narrow the filters). Each download is written to the audit log (`register_exported`, with its filters and row count) |
| `POST /v1/feedback` | client | `record_feedback`; the client and person come from the key, never the body |
| `GET /v1/feedback?status=received` | reviewer | the review queue (storage on) |
| `POST /v1/feedback/{id}/review` | reviewer | `accepted` / `rejected`, scope `client` / `general`; the reviewer is the key |
| `POST /v1/admin/pause`, `/resume` | admin | the kill switch |

- **Keys** (`config/api_keys.yml`, never committed): name, role (`service`, `client`, `reviewer`, `admin`,
  `gateway`), and the client for client keys. Sent as `Authorization: Bearer <key>`. Another caller's job answers
  404, the same as no job, and the attempt is written to the audit log as `access_denied`.
- **People, through a gateway key:** a front end's gateway holds a `gateway` key and names the signed-in person in
  `X-User`, `X-Department` and `X-Roles` (header names in `api:`). A gateway request must name a person, and no other
  key's request may (`400`). A person may start, read and cancel their own analyses when one of their roles is listed
  in `api.analysis_roles` (none by default), and read the register (a regulation's requirements aren't one
  person's; register reads aren't written to the audit log, as analysis reads aren't; register downloads are, as analysis exports are); corrections, the review queue and pause stay closed to people for now.
  Jobs record the person (`submitted_by`) and every audit entry names them beside the key. The request limit is per
  person; the daily cost cap stays per key, so it covers all of a gateway's people together.
- **Front-end developers running UC-15 behind the suite gateway:** see compliance-suite-gateway
  `docs/FRONTEND_NOTES.md`, "Running UC-15 on your own machine": each machine makes its own `gateway` key, how to
  tell a key mismatch from a sign-in problem, and what works without the OpenRouter key.
- **Reading a result in pages:** `GET /v1/analyses/{id}/requirements` (filters `q`, `disposition`, `type`, `review`,
  `document`), `/requirements/{local_id}` (one requirement with its activity and source text), `/activities`
  (filters `needed`, default true, `priority`, `frequency_type`, `department`), `/flags` and `/sections`. Lists come
  as `{total, page, size, items}`, 50 a page by default and at most 200. `409` before the job is done, `410` once
  its result is deleted. A person's `GET /v1/analyses/{id}` gives summary counts instead of the full result; a
  machine caller's still gives the whole result.
- **Export:** `GET /v1/analyses/{id}/export?format=xlsx|csv|json` (default `xlsx`) downloads a finished result:
  Excel with Requirements, Activities and About sheets; CSV as one table (`&table=requirements|activities`), UTF-8
  with a byte-order mark; JSON as the full result with `format_version`. Row 1 of every sheet and CSV is the AI
  notice. Cell text never runs as a formula (Excel cells are stored as text; a CSV cell starting with `=` `+` `-`
  `@` gets a leading apostrophe). Same access as the paged reads; each export is audited as `result_exported`.
- **Progress:** every job view carries `progress: {step, of, name, done, total}` (null until the job starts) and
  `steps`, the names of its steps: reading, extraction, quotes, gap check, classification, reviewer, duplicates,
  activities, saving (a requirements-only job stops after duplicates, so 7). `done` and `total` count the step's
  sections or batches. After a job ends it shows the last step reached. The library reports it through an
  optional `on_progress(step, done, total)` hook (`processor/progress.py`); without the hook nothing changes.
- **Listing analyses:** `GET /v1/analyses?archived=` lists the caller's own analyses, one row per regulation with
  its earlier versions under `versions`, newest first, each marked `result: available` or `deleted` (job rows
  outlive their results), with `summary`: the same counts as the job view while the result is there, else `null`
  (saved with the result; older jobs get theirs the first time they're listed; migration `002_job_summary`). Not
  paged. `GET /v1/analyses/activity` gives those that ended in the last 7 days, at most
  30, for a notification bell. `POST /v1/analyses/{id}/archive` and `/restore` hide an ended analysis from the
  list or show it again; both are audited. Jobs keep their title, regulator, reference and version ID for the list.
- **Jobs**, storage on: kept in `uc15.job` in UC-15's own database (`api/jobs_sqlserver.py`), with each key's
  daily spend and the pause switch. **Results are kept**: nothing is purged, so a finished result never answers
  `410`. Several service processes can share it. Each job records the regulation and version it saved under, which
  is how the register links a row to the caller's own analysis.
- **Register reads** (`storage/register.py`): read-only queries for the `/v1/register/...` routes, kept apart from
  the save path; paging and filtering in SQL, every value a parameter.
  Storage off (development and tests): `api_data/jobs.sqlite3`, which the service creates itself; there results are
  deleted 7 days after the job finished (`result_days`), a machine caller's also 60 minutes after first collected,
  and past that reading one answers `410`; one service process only. Either way the documents are never kept: a
  job cut off by a restart is marked `interrupted`; send it again.
- **Checks before every model call** (nothing is sent for a call they stop): the kill switch, cancel, the cost
  caps per job and per key per day, and for `client_document: true`, a local model only (a hosted host stops
  the job with `stopped`).
- **Limits:** documents, characters, file size, request size, findings per request, requests per minute per key;
  one job at a time per regulation (`409`). All in `config/uc15.yml`'s `api:` section
  (`config/uc15.example.yml`). A gateway in front of the API must allow requests of `max_body_bytes` (80 MB):
  a 25 MB file sent as base64 JSON is about 34 MB.
- **Every file is checked before anything reads it** (`api/upload_guard.py`, UC-108's limits), through either
  endpoint: a PDF must open, not be password-protected and have 1 to 2,000 pages; a Word file must be a real
  `.docx` that doesn't unpack to an unreasonable size; anything else is refused. `422` with a plain message, and
  no job. A document sent as a file alone whose file the reader can't read fails its job, rather than finishing
  with nothing found.
- **Audit log** (storage on: `uc15.audit_event`, append-only, a trigger refuses any change; storage off:
  `api_data/audit.jsonl`): every job, model call (model, host, tokens, cost, fingerprints), cancel, feedback and
  review decision, and every attempt to reach another caller's job, with the caller and request ID; each entry
  carries the previous entry's hash. `python -m api.audit verify` checks the chain (the table with storage on).
  Never document text, findings or comments.
- **Errors:** `401` / `403` keys, `404`, `409`, `413` size, `422` bad body (with the problems), `429` limits, `503`
  paused or no storage; an unexpected error answers `{"error": "internal error", "request_id"}`, details only in
  the server log. Every reply has `X-Request-ID`.
- With storage on, a job saves exactly as `uc15.analyze` does (so the database rules apply). Model calls go
  through the one configured client, so a company gateway can be set in `config/llm.yml`.
- Library hook behind it: `analyze(..., hooks={"before_call": f, "on_usage": g})`; `before_call(client)` may raise
  `processor.llm_client.RunStopped`, which stops the whole run.

### Docker image

`Dockerfile` builds the API as a Linux image: Python 3.14, ODBC Driver 18, torch from the CPU index, the similarity
model baked in, an ordinary user, the API on port 8015. Only code goes in (`.dockerignore`): no `.env`,
`config/*.yml`, API keys, job data or tests.
- Run it with the suite gateway's `docker/compose.uc15.yml` (compliance-suite-gateway, README "Run in Docker"). It
  mounts this checkout's `.env` and `config/` read-only, and sets `UC15_DB` to a SQL login (`uc15_app`, read, write
  and execute on `uc15` only), because a Linux container can't use Windows sign-in.
- The database must already be migrated (`storage/migrate.py`, run with a login that may create tables).
- The API's own port isn't published: callers go through the gateway, with the `gateway` key in its `secrets.conf`.

## 3. Verify a new install

```
pip check
python -c "import pyodbc; print(pyodbc.drivers())"
python -m pytest -q tests
```

Expect: no broken requirements; the ODBC driver in the list; every test passing.
The tests use fakes only: no database, no network (`tests/test_sqlserver.py` is skipped unless `UC15_TEST_DB` is set). Run them without
`config/llm.yml` and without `LLM_MODEL` or `LLM_DETERMINISTIC=0` set, or some fail.

## 4. UC-2's database (history)

Until 2026-12-07 UC-15 saved into UC-2's database, alongside UC-2's own copy of this code. Since then it uses only its
own database (§1): the two no longer share a saved model, usage table, requirement IDs or tables, and UC-15 never
writes to UC-2's database. The additions UC-15 made there in November (`storage/setup.sql`) stay; they were additions
only. UC-15's own test rows there were not carried over: the register starts empty and fills as regulations are
analysed.

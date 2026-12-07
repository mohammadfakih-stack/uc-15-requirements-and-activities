-- UC-15's own database, migration 001 (tracker UC-15-T26; design: Obsidian 4 - UCs/UC-15/4 - Own Database Design).
--
-- Everything UC-15 keeps lives in schema uc15 of its own database: jobs and their results (kept, never purged),
-- daily spend, the pause switch, the audit log (append-only, hash chained), the regulations and versions it has
-- analysed, and the register (requirements, activities, their version spans, review flags, sentences without a
-- requirement, client corrections, model usage). No foreign key points outside this database.
--
-- Follows UC-108's database standard: BIGINT keys, UTC DATETIME2(3) times, JSON in NVARCHAR(MAX) with ISJSON
-- checks, states as VARCHAR with CHECK IN (...), archive instead of delete, an append-only audit table.
-- The register tables keep the names and columns UC-15's register code has always used (from UC-2's database), so
-- that code changes only by the schema prefix.
--
-- Re-runnable: every step checks first. Applied by `python -m storage.migrate --apply`, never by the app; the last
-- statement records it in uc15.schema_version, which the app checks at start-up. Batches are separated by GO lines.

IF SCHEMA_ID('uc15') IS NULL EXEC('CREATE SCHEMA uc15');
GO

IF OBJECT_ID('uc15.schema_version', 'U') IS NULL
CREATE TABLE uc15.schema_version (
    version     INT           NOT NULL CONSTRAINT PK_schema_version PRIMARY KEY,
    name        NVARCHAR(200) NOT NULL,
    applied_at  DATETIME2(3)  NOT NULL CONSTRAINT DF_schema_version_applied_at DEFAULT (SYSUTCDATETIME())
);
GO

-- IDs for regulations and versions UC-15 meets outside the library (uploaded files, or a library record sent
-- without a version): far above any library ID, so the two never collide.
IF OBJECT_ID('uc15.local_id', 'SO') IS NULL
CREATE SEQUENCE uc15.local_id AS BIGINT START WITH 1000000000000 INCREMENT BY 1;
GO

-- ---------------------------------------------------------------------------------------------------- sources --
IF OBJECT_ID('uc15.regulation', 'U') IS NULL
CREATE TABLE uc15.regulation (
    regulation_id  BIGINT         NOT NULL CONSTRAINT PK_regulation PRIMARY KEY,
    source         VARCHAR(10)    NOT NULL CONSTRAINT CK_regulation_source CHECK (source IN ('library', 'upload')),
    title          NVARCHAR(500)  NULL,
    regulator      NVARCHAR(300)  NULL,
    reference      NVARCHAR(300)  NULL,
    created_at     DATETIME2(3)   NOT NULL CONSTRAINT DF_regulation_created_at DEFAULT (SYSUTCDATETIME()),
    updated_at     DATETIME2(3)   NULL
);
GO

IF OBJECT_ID('uc15.regulation_version', 'U') IS NULL
CREATE TABLE uc15.regulation_version (
    version_id        BIGINT        NOT NULL CONSTRAINT PK_regulation_version PRIMARY KEY,
    regulation_id     BIGINT        NOT NULL CONSTRAINT FK_regulation_version_regulation
                                             REFERENCES uc15.regulation (regulation_id),
    source            VARCHAR(10)   NOT NULL CONSTRAINT CK_regulation_version_source CHECK (source IN ('library', 'upload')),
    content_sha256    CHAR(64)      NULL,
    publication_date  NVARCHAR(50)  NULL,
    created_at        DATETIME2(3)  NOT NULL CONSTRAINT DF_regulation_version_created_at DEFAULT (SYSUTCDATETIME())
);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_regulation_version_content')
CREATE NONCLUSTERED INDEX IX_regulation_version_content ON uc15.regulation_version (regulation_id, content_sha256);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_regulation_version_upload_content')
CREATE NONCLUSTERED INDEX IX_regulation_version_upload_content ON uc15.regulation_version (source, content_sha256);
GO

-- ---------------------------------------------------------------------------------------------------- jobs --
IF OBJECT_ID('uc15.job', 'U') IS NULL
CREATE TABLE uc15.job (
    job_id            CHAR(16)       NOT NULL CONSTRAINT PK_job PRIMARY KEY,
    caller            NVARCHAR(100)  NOT NULL,
    submitted_by      NVARCHAR(200)  NULL,
    kind              VARCHAR(20)    NOT NULL CONSTRAINT CK_job_kind CHECK (kind IN ('full', 'requirements')),
    state             VARCHAR(20)    NOT NULL CONSTRAINT CK_job_state CHECK (state IN (
                          'queued', 'running', 'done', 'failed', 'cancelled', 'stopped', 'interrupted')),
    idempotency_key   NVARCHAR(200)  NULL,
    input_sha256      CHAR(64)       NOT NULL,
    regulation_id     BIGINT         NULL,
    version_id        BIGINT         NULL,
    saved_regulation_id BIGINT       NULL,
    saved_version_id  BIGINT         NULL,
    request_id        VARCHAR(40)    NULL,
    title             NVARCHAR(500)  NULL,
    regulator         NVARCHAR(300)  NULL,
    reference         NVARCHAR(300)  NULL,
    created_at        DATETIME2(3)   NOT NULL,
    started_at        DATETIME2(3)   NULL,
    finished_at       DATETIME2(3)   NULL,
    collected_at      DATETIME2(3)   NULL,
    cost_usd          FLOAT          NOT NULL CONSTRAINT DF_job_cost_usd DEFAULT (0),
    model_calls       INT            NOT NULL CONSTRAINT DF_job_model_calls DEFAULT (0),
    cancel_requested  BIT            NOT NULL CONSTRAINT DF_job_cancel_requested DEFAULT (0),
    status            VARCHAR(30)    NULL,
    error             NVARCHAR(400)  NULL,
    result            NVARCHAR(MAX)  NULL CONSTRAINT CK_job_result_json CHECK (result IS NULL OR ISJSON(result) = 1),
    step              VARCHAR(40)    NULL,
    progress_done     INT            NULL,
    progress_total    INT            NULL,
    archived_at       DATETIME2(3)   NULL,
    archived_by       NVARCHAR(200)  NULL,
    seq               BIGINT         IDENTITY(1,1) NOT NULL
);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_job_owner')
CREATE NONCLUSTERED INDEX IX_job_owner ON uc15.job (caller, submitted_by, archived_at, created_at);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_job_regulation')
CREATE NONCLUSTERED INDEX IX_job_regulation ON uc15.job (regulation_id, state);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'UQ_job_idempotency')
CREATE UNIQUE NONCLUSTERED INDEX UQ_job_idempotency ON uc15.job (caller, submitted_by, idempotency_key)
    WHERE idempotency_key IS NOT NULL;
GO

IF OBJECT_ID('uc15.spend', 'U') IS NULL
CREATE TABLE uc15.spend (
    caller    NVARCHAR(100) NOT NULL,
    day       DATE          NOT NULL,
    cost_usd  FLOAT         NOT NULL CONSTRAINT DF_spend_cost_usd DEFAULT (0),
    CONSTRAINT PK_spend PRIMARY KEY (caller, day)
);
GO

IF OBJECT_ID('uc15.service_setting', 'U') IS NULL
CREATE TABLE uc15.service_setting (
    name        VARCHAR(50)   NOT NULL CONSTRAINT PK_service_setting PRIMARY KEY,
    value       NVARCHAR(200) NOT NULL,
    updated_at  DATETIME2(3)  NOT NULL CONSTRAINT DF_service_setting_updated_at DEFAULT (SYSUTCDATETIME())
);
GO

-- ---------------------------------------------------------------------------------------------------- audit --
-- One row per event: who, when, which job, fingerprints, models, costs, decisions; never document text, findings
-- or comments. Each row carries the hash of the row before it (api/audit.py), and the trigger refuses any change.
IF OBJECT_ID('uc15.audit_event', 'U') IS NULL
CREATE TABLE uc15.audit_event (
    audit_id          BIGINT         IDENTITY(1,1) NOT NULL CONSTRAINT PK_audit_event PRIMARY KEY,
    ts                VARCHAR(40)    NOT NULL,
    event             VARCHAR(50)    NOT NULL,
    job_id            CHAR(16)       NULL,
    caller            NVARCHAR(100)  NULL,
    person            NVARCHAR(200)  NULL,
    request_id        VARCHAR(40)    NULL,
    entry             NVARCHAR(MAX)  NOT NULL CONSTRAINT CK_audit_event_entry_json CHECK (ISJSON(entry) = 1),
    prev_row_hash     CHAR(64)       NOT NULL,
    current_row_hash  CHAR(64)       NOT NULL
);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_audit_event_job')
CREATE NONCLUSTERED INDEX IX_audit_event_job ON uc15.audit_event (job_id) WHERE job_id IS NOT NULL;
GO
IF OBJECT_ID('uc15.TR_audit_event_append_only', 'TR') IS NULL
EXEC('CREATE TRIGGER uc15.TR_audit_event_append_only ON uc15.audit_event INSTEAD OF UPDATE, DELETE AS
BEGIN
    SET NOCOUNT ON;
    THROW 51000, ''uc15.audit_event is append-only'', 1;
END');
GO

-- ---------------------------------------------------------------------------------------------------- register --
IF OBJECT_ID('uc15.RequirementType', 'U') IS NULL
CREATE TABLE uc15.RequirementType (
    requirement_type_id  INT           NOT NULL CONSTRAINT PK_RequirementType PRIMARY KEY,
    name                 NVARCHAR(100) NOT NULL CONSTRAINT UQ_RequirementType_name UNIQUE
);
GO
-- The 14 types, in UC-2's id order (read 2026-11-20); uc15.py's DEFAULT_REQUIREMENT_TYPES is the same list.
IF NOT EXISTS (SELECT 1 FROM uc15.RequirementType)
INSERT INTO uc15.RequirementType (requirement_type_id, name) VALUES
    (1, N'Reporting'), (2, N'Quantitative'), (3, N'Event-Driven'), (4, N'Principle'), (5, N'Qualitative'),
    (6, N'Approval'), (7, N'Data Retention'), (8, N'Implementation'), (9, N'Policy and Procedure'), (10, N'Review'),
    (11, N'Training'), (12, N'Assessment'), (13, N'Framework'), (14, N'Monitoring');
GO

IF OBJECT_ID('uc15.Requirement', 'U') IS NULL
CREATE TABLE uc15.Requirement (
    requirement_id       BIGINT         IDENTITY(1,1) NOT NULL CONSTRAINT PK_Requirement PRIMARY KEY,
    regulation_id        BIGINT         NOT NULL CONSTRAINT FK_Requirement_regulation
                                                 REFERENCES uc15.regulation (regulation_id),
    ref_key              NVARCHAR(500)  NOT NULL CONSTRAINT UQ_Requirement_ref_key UNIQUE,
    title                NVARCHAR(500)  NULL,
    description          NVARCHAR(MAX)  NULL,
    source_reference     NVARCHAR(500)  NULL,
    source_refs          NVARCHAR(MAX)  NULL CONSTRAINT CK_Requirement_source_refs_json CHECK (source_refs IS NULL OR ISJSON(source_refs) = 1),
    requirement_type_id  INT            NULL CONSTRAINT FK_Requirement_type REFERENCES uc15.RequirementType (requirement_type_id),
    actor                NVARCHAR(500)  NULL,
    nature               NVARCHAR(50)   NULL CONSTRAINT CK_Requirement_nature CHECK (nature IS NULL OR nature IN (
                             'mandatory', 'prohibition', 'conditional', 'discretionary', 'definition', 'informational')),
    condition_text       NVARCHAR(MAX)  NULL,
    cross_references     NVARCHAR(MAX)  NULL CONSTRAINT CK_Requirement_cross_references_json CHECK (cross_references IS NULL OR ISJSON(cross_references) = 1),
    disposition          NVARCHAR(10)   NULL CONSTRAINT CK_Requirement_disposition CHECK (disposition IS NULL OR disposition IN (
                             'OBL', 'COND', 'REG', 'DEF', 'INFO')),
    disposition_reason   NVARCHAR(1000) NULL,
    review_reasons       NVARCHAR(MAX)  NULL CONSTRAINT CK_Requirement_review_reasons_json CHECK (review_reasons IS NULL OR ISJSON(review_reasons) = 1),
    found_by             NVARCHAR(30)   NULL,
    pending_labels       NVARCHAR(400)  NULL,
    status               VARCHAR(1)     NULL,
    created_on           DATETIME2(3)   NOT NULL CONSTRAINT DF_Requirement_created_on DEFAULT (SYSUTCDATETIME()),
    updated_on           DATETIME2(3)   NULL
);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_Requirement_regulation')
CREATE NONCLUSTERED INDEX IX_Requirement_regulation ON uc15.Requirement (regulation_id, disposition);
GO

IF OBJECT_ID('uc15.RequirementSpan', 'U') IS NULL
CREATE TABLE uc15.RequirementSpan (
    span_id                   BIGINT IDENTITY(1,1) NOT NULL CONSTRAINT PK_RequirementSpan PRIMARY KEY,
    requirement_id            BIGINT NOT NULL CONSTRAINT FK_RequirementSpan_requirement REFERENCES uc15.Requirement (requirement_id),
    introduced_in_version_id  BIGINT NOT NULL CONSTRAINT FK_RequirementSpan_introduced REFERENCES uc15.regulation_version (version_id),
    superseded_in_version_id  BIGINT NULL CONSTRAINT FK_RequirementSpan_superseded REFERENCES uc15.regulation_version (version_id)
);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_RequirementSpan_requirement')
CREATE NONCLUSTERED INDEX IX_RequirementSpan_requirement ON uc15.RequirementSpan (requirement_id);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'UQ_RequirementSpan_one_open')
CREATE UNIQUE NONCLUSTERED INDEX UQ_RequirementSpan_one_open ON uc15.RequirementSpan (requirement_id)
    WHERE superseded_in_version_id IS NULL;
GO

IF OBJECT_ID('uc15.Activity', 'U') IS NULL
CREATE TABLE uc15.Activity (
    activity_id              BIGINT         IDENTITY(1,1) NOT NULL CONSTRAINT PK_Activity PRIMARY KEY,
    requirement_id           BIGINT         NOT NULL CONSTRAINT FK_Activity_requirement REFERENCES uc15.Requirement (requirement_id),
    ref_key                  NVARCHAR(500)  NOT NULL CONSTRAINT UQ_Activity_ref_key UNIQUE,
    title                    NVARCHAR(500)  NULL,
    description              NVARCHAR(MAX)  NULL,
    frequency                NVARCHAR(500)  NULL,
    frequency_type           NVARCHAR(20)   NULL CONSTRAINT CK_Activity_frequency_type CHECK (frequency_type IS NULL OR frequency_type IN (
                                 'One-Time', 'Recurring', 'Event-Driven')),
    priority                 NVARCHAR(50)   NULL,
    evidence_expected        NVARCHAR(MAX)  NULL,
    suggested_activity_type  NVARCHAR(200)  NULL,
    suggested_department     NVARCHAR(255)  NULL,
    review_reasons           NVARCHAR(MAX)  NULL CONSTRAINT CK_Activity_review_reasons_json CHECK (review_reasons IS NULL OR ISJSON(review_reasons) = 1),
    status                   VARCHAR(1)     NULL,
    created_on               DATETIME2(3)   NOT NULL CONSTRAINT DF_Activity_created_on DEFAULT (SYSUTCDATETIME()),
    updated_on               DATETIME2(3)   NULL
);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_Activity_requirement')
CREATE NONCLUSTERED INDEX IX_Activity_requirement ON uc15.Activity (requirement_id);
GO

IF OBJECT_ID('uc15.ActivitySpan', 'U') IS NULL
CREATE TABLE uc15.ActivitySpan (
    span_id                   BIGINT IDENTITY(1,1) NOT NULL CONSTRAINT PK_ActivitySpan PRIMARY KEY,
    activity_id               BIGINT NOT NULL CONSTRAINT FK_ActivitySpan_activity REFERENCES uc15.Activity (activity_id),
    introduced_in_version_id  BIGINT NOT NULL CONSTRAINT FK_ActivitySpan_introduced REFERENCES uc15.regulation_version (version_id),
    superseded_in_version_id  BIGINT NULL CONSTRAINT FK_ActivitySpan_superseded REFERENCES uc15.regulation_version (version_id)
);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_ActivitySpan_activity')
CREATE NONCLUSTERED INDEX IX_ActivitySpan_activity ON uc15.ActivitySpan (activity_id);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'UQ_ActivitySpan_one_open')
CREATE UNIQUE NONCLUSTERED INDEX UQ_ActivitySpan_one_open ON uc15.ActivitySpan (activity_id)
    WHERE superseded_in_version_id IS NULL;
GO

-- Section-level flags: text that tries to instruct the AI, a section whose 'shall/must' sentences gave nothing,
-- hidden characters. One open flag per section and check.
IF OBJECT_ID('uc15.RegulationReviewFlag', 'U') IS NULL
CREATE TABLE uc15.RegulationReviewFlag (
    flag_id        BIGINT        IDENTITY(1,1) NOT NULL CONSTRAINT PK_RegulationReviewFlag PRIMARY KEY,
    regulation_id  BIGINT        NOT NULL CONSTRAINT FK_RegulationReviewFlag_regulation REFERENCES uc15.regulation (regulation_id),
    version_id     BIGINT        NOT NULL CONSTRAINT FK_RegulationReviewFlag_version REFERENCES uc15.regulation_version (version_id),
    document       NVARCHAR(200) NOT NULL CONSTRAINT DF_RegulationReviewFlag_document DEFAULT ('main_body'),
    section        NVARCHAR(500) NOT NULL,
    check_name     NVARCHAR(50)  NOT NULL,
    detail         NVARCHAR(MAX) NULL,
    raised_at      DATETIME2(3)  NOT NULL CONSTRAINT DF_RegulationReviewFlag_raised_at DEFAULT (SYSUTCDATETIME()),
    cleared_at     DATETIME2(3)  NULL,
    cleared_by     NVARCHAR(200) NULL
);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'UQ_RegulationReviewFlag_one_open')
CREATE UNIQUE NONCLUSTERED INDEX UQ_RegulationReviewFlag_one_open
    ON uc15.RegulationReviewFlag (regulation_id, document, section, check_name) WHERE cleared_at IS NULL;
GO

IF OBJECT_ID('uc15.SentenceWithoutRequirement', 'U') IS NULL
CREATE TABLE uc15.SentenceWithoutRequirement (
    sentence_id    BIGINT        IDENTITY(1,1) NOT NULL CONSTRAINT PK_SentenceWithoutRequirement PRIMARY KEY,
    regulation_id  BIGINT        NOT NULL CONSTRAINT FK_SentenceWithoutRequirement_regulation REFERENCES uc15.regulation (regulation_id),
    version_id     BIGINT        NOT NULL CONSTRAINT FK_SentenceWithoutRequirement_version REFERENCES uc15.regulation_version (version_id),
    sentence_key   CHAR(10)      NOT NULL,
    reason         NVARCHAR(300) NULL,
    recorded_at    DATETIME2(3)  NOT NULL CONSTRAINT DF_SentenceWithoutRequirement_recorded_at DEFAULT (SYSUTCDATETIME()),
    CONSTRAINT UQ_SentenceWithoutRequirement UNIQUE (regulation_id, sentence_key)
);
GO

-- Client corrections: kept as received, reapplied to that client's results; the comment never reaches a model.
IF OBJECT_ID('uc15.RequirementFeedback', 'U') IS NULL
CREATE TABLE uc15.RequirementFeedback (
    feedback_id    BIGINT         IDENTITY(1,1) NOT NULL CONSTRAINT PK_RequirementFeedback PRIMARY KEY,
    regulation_id  BIGINT         NOT NULL CONSTRAINT FK_RequirementFeedback_regulation REFERENCES uc15.regulation (regulation_id),
    ref_key        NVARCHAR(500)  NULL,
    client         NVARCHAR(200)  NOT NULL,
    person         NVARCHAR(200)  NOT NULL,
    kind           NVARCHAR(30)   NOT NULL CONSTRAINT CK_RequirementFeedback_kind CHECK (kind IN (
                       'missed', 'not_a_requirement', 'wrong_label', 'wrong_activity', 'bad_quote')),
    value          NVARCHAR(MAX)  NULL,
    comment        NVARCHAR(1000) NULL,
    comment_flag   NVARCHAR(400)  NULL,
    status         NVARCHAR(20)   NOT NULL CONSTRAINT DF_RequirementFeedback_status DEFAULT ('received')
                                  CONSTRAINT CK_RequirementFeedback_status CHECK (status IN ('received', 'accepted', 'rejected')),
    scope          NVARCHAR(20)   NOT NULL CONSTRAINT DF_RequirementFeedback_scope DEFAULT ('client')
                                  CONSTRAINT CK_RequirementFeedback_scope CHECK (scope IN ('client', 'general')),
    received_at    DATETIME2(3)   NOT NULL CONSTRAINT DF_RequirementFeedback_received_at DEFAULT (SYSUTCDATETIME()),
    reviewed_by    NVARCHAR(200)  NULL,
    reviewed_at    DATETIME2(3)   NULL,
    CONSTRAINT CK_RequirementFeedback_key CHECK (ref_key IS NOT NULL OR kind = 'missed')
);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_RequirementFeedback_regulation_client')
CREATE NONCLUSTERED INDEX IX_RequirementFeedback_regulation_client ON uc15.RequirementFeedback (regulation_id, client);
GO

-- One row per model call this app made, with the job it was for.
IF OBJECT_ID('uc15.llm_usage', 'U') IS NULL
CREATE TABLE uc15.llm_usage (
    id                 BIGINT         IDENTITY(1,1) NOT NULL CONSTRAINT PK_llm_usage PRIMARY KEY,
    created_at         DATETIME2(3)   NOT NULL CONSTRAINT DF_llm_usage_created_at DEFAULT (SYSUTCDATETIME()),
    job_id             CHAR(16)       NULL,
    model              NVARCHAR(200)  NOT NULL,
    provider           NVARCHAR(100)  NULL,
    prompt_tokens      INT            NOT NULL CONSTRAINT DF_llm_usage_prompt_tokens DEFAULT (0),
    completion_tokens  INT            NOT NULL CONSTRAINT DF_llm_usage_completion_tokens DEFAULT (0),
    cached_tokens      INT            NOT NULL CONSTRAINT DF_llm_usage_cached_tokens DEFAULT (0),
    cost_usd           DECIMAL(18,8)  NULL,
    step               NVARCHAR(100)  NULL,
    regulation_id      BIGINT         NULL,
    version_id         BIGINT         NULL,
    model_name         NVARCHAR(100)  NULL,
    provider_name      NVARCHAR(50)   NULL,
    seconds            FLOAT          NULL,
    attempts           INT            NULL,
    finish_reason      NVARCHAR(30)   NULL,
    input_sha256       CHAR(64)       NULL,
    output_sha256      CHAR(64)       NULL
);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_llm_usage_job')
CREATE NONCLUSTERED INDEX IX_llm_usage_job ON uc15.llm_usage (job_id) WHERE job_id IS NOT NULL;
GO

IF NOT EXISTS (SELECT 1 FROM uc15.schema_version WHERE version = 1)
INSERT INTO uc15.schema_version (version, name) VALUES (1, N'001_own_database');
GO

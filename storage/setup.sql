-- UC-15's database setup (CHG-035, docs/DATABASE_PROPOSAL.md, cleared by the lead 2026-11-20; found_by and
-- RequirementFeedback added 2026-11-22 for CHG-029 / CHG-030).
--
-- Every structure change UC-15 needs, made once by whoever the user chooses, never as a side effect of a run.
-- Additions only: nothing existing is changed or removed, so UC-2's current reads keep working.
-- Every step checks first, so running the script twice is harmless.
-- Run it with storage/setup.py (prints it; --check compiles it without executing; --apply runs it).
-- Batches are separated by GO lines.

-- 1. The per-call record on llm_usage (CHG-005): which model and host answered, how long it took, how many tries,
--    why the reply ended, and fingerprints of what was sent and received (not the text). The same columns as
--    storage/llm_settings._RECORD_COLUMNS.
IF COL_LENGTH('dbo.llm_usage', 'model_name') IS NULL ALTER TABLE dbo.llm_usage ADD model_name NVARCHAR(100) NULL;
GO
IF COL_LENGTH('dbo.llm_usage', 'provider_name') IS NULL ALTER TABLE dbo.llm_usage ADD provider_name NVARCHAR(50) NULL;
GO
IF COL_LENGTH('dbo.llm_usage', 'seconds') IS NULL ALTER TABLE dbo.llm_usage ADD seconds FLOAT NULL;
GO
IF COL_LENGTH('dbo.llm_usage', 'attempts') IS NULL ALTER TABLE dbo.llm_usage ADD attempts INT NULL;
GO
IF COL_LENGTH('dbo.llm_usage', 'finish_reason') IS NULL ALTER TABLE dbo.llm_usage ADD finish_reason NVARCHAR(30) NULL;
GO
IF COL_LENGTH('dbo.llm_usage', 'input_sha256') IS NULL ALTER TABLE dbo.llm_usage ADD input_sha256 CHAR(64) NULL;
GO
IF COL_LENGTH('dbo.llm_usage', 'output_sha256') IS NULL ALTER TABLE dbo.llm_usage ADD output_sha256 CHAR(64) NULL;
GO

-- 2. Row-level review flags (OI-04, OI-49): why a person should look at a requirement or an activity, as a JSON
--    list of reasons ("quote not found", "reviewer: disposition OBL -> INFO (...)", ...). UC-15 only adds them.
IF COL_LENGTH('dbo.Requirement', 'review_reasons') IS NULL ALTER TABLE dbo.Requirement ADD review_reasons NVARCHAR(MAX) NULL;
GO
IF COL_LENGTH('dbo.Activity', 'review_reasons') IS NULL ALTER TABLE dbo.Activity ADD review_reasons NVARCHAR(MAX) NULL;
GO

-- 3. Where a requirement came from, when not the extraction itself (CHG-027 / CHG-029 / CHG-028):
--    'gap check', 'review' or 'client feedback'. NULL: the extraction.
IF COL_LENGTH('dbo.Requirement', 'found_by') IS NULL ALTER TABLE dbo.Requirement ADD found_by NVARCHAR(30) NULL;
GO
-- CHG-034 (2026-11-22): the label a run proposed for a stored requirement but that isn't saved yet (JSON:
-- disposition, requirement_type). The stored label changes only when the next run agrees.
IF COL_LENGTH('dbo.Requirement', 'pending_labels') IS NULL ALTER TABLE dbo.Requirement ADD pending_labels NVARCHAR(400) NULL;
GO

-- 4. Section-level review flags (OI-04, OI-49): text in a section that tries to instruct the AI, a section where
--    2 or more 'shall/must' sentences gave no requirement, hidden characters in a document. The only evidence when an
--    injection leaves no requirement to attach a flag to. UC-15 raises them; a person clears them in UC-2's app.
--    One open flag per section and check.
IF OBJECT_ID('dbo.RegulationReviewFlag', 'U') IS NULL
CREATE TABLE dbo.RegulationReviewFlag (
    flag_id        INT IDENTITY(1,1) NOT NULL CONSTRAINT PK_RegulationReviewFlag PRIMARY KEY,
    regulation_id  BIGINT        NOT NULL CONSTRAINT FK_RegulationReviewFlag_Regulation
                                          REFERENCES dbo.regulations (id),
    version_id     INT           NOT NULL CONSTRAINT FK_RegulationReviewFlag_Version
                                          REFERENCES dbo.regulation_versions (version_id),
    document       NVARCHAR(200) NOT NULL CONSTRAINT DF_RegulationReviewFlag_document DEFAULT ('main_body'),
    section        NVARCHAR(500) NOT NULL,
    check_name     NVARCHAR(50)  NOT NULL,
    detail         NVARCHAR(MAX) NULL,
    raised_at      DATETIME2(7)  NOT NULL CONSTRAINT DF_RegulationReviewFlag_raised_at DEFAULT (SYSDATETIME()),
    cleared_at     DATETIME2(7)  NULL,
    cleared_by     NVARCHAR(200) NULL
);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_RegulationReviewFlag_Regulation')
CREATE NONCLUSTERED INDEX IX_RegulationReviewFlag_Regulation ON dbo.RegulationReviewFlag (regulation_id);
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'UQ_RegulationReviewFlag_OneOpenFlag')
CREATE UNIQUE NONCLUSTERED INDEX UQ_RegulationReviewFlag_OneOpenFlag
    ON dbo.RegulationReviewFlag (regulation_id, document, section, check_name) WHERE cleared_at IS NULL;
GO

-- 5. Sentences that legitimately gave no requirement (OI-33, proposal change 2): a 'shall/must' sentence such as
--    '... shall execute our present decree'. Remembered so an unchanged article holding one isn't re-analysed every
--    run; only a real gap (e.g. a requirement held back by a failed run) triggers a re-analysis.
IF OBJECT_ID('dbo.SentenceWithoutRequirement', 'U') IS NULL
CREATE TABLE dbo.SentenceWithoutRequirement (
    sentence_id    INT IDENTITY(1,1) NOT NULL CONSTRAINT PK_SentenceWithoutRequirement PRIMARY KEY,
    regulation_id  BIGINT        NOT NULL CONSTRAINT FK_SentenceWithoutRequirement_Regulation
                                          REFERENCES dbo.regulations (id),
    version_id     INT           NOT NULL CONSTRAINT FK_SentenceWithoutRequirement_Version
                                          REFERENCES dbo.regulation_versions (version_id),
    sentence_key   CHAR(10)      NOT NULL,
    reason         NVARCHAR(300) NULL,
    recorded_at    DATETIME2(7)  NOT NULL CONSTRAINT DF_SentenceWithoutRequirement_recorded_at DEFAULT (SYSDATETIME()),
    CONSTRAINT UQ_SentenceWithoutRequirement UNIQUE (regulation_id, sentence_key)
);
GO

-- 6. Client corrections (CHG-030, feedback loop 2): the findings of processor/feedback.py, kept and reapplied by key
--    when the same content is analysed again. The comment is for people only and never reaches a model. A finding
--    applies to its client's results until a reviewer accepts it; only accepted ones feed the test set (CHG-031).
IF OBJECT_ID('dbo.RequirementFeedback', 'U') IS NULL
CREATE TABLE dbo.RequirementFeedback (
    feedback_id    INT IDENTITY(1,1) NOT NULL CONSTRAINT PK_RequirementFeedback PRIMARY KEY,
    regulation_id  BIGINT        NOT NULL CONSTRAINT FK_RequirementFeedback_Regulation
                                          REFERENCES dbo.regulations (id),
    ref_key        NVARCHAR(500) NULL,
    client         NVARCHAR(200) NOT NULL,
    person         NVARCHAR(200) NOT NULL,
    kind           NVARCHAR(30)  NOT NULL CONSTRAINT CK_RequirementFeedback_Kind CHECK (kind IN (
                       'missed', 'not_a_requirement', 'wrong_label', 'wrong_activity', 'bad_quote')),
    value          NVARCHAR(MAX) NULL,
    comment        NVARCHAR(1000) NULL,
    comment_flag   NVARCHAR(400) NULL,
    status         NVARCHAR(20)  NOT NULL CONSTRAINT DF_RequirementFeedback_status DEFAULT ('received')
                                          CONSTRAINT CK_RequirementFeedback_Status CHECK (status IN (
                       'received', 'accepted', 'rejected')),
    scope          NVARCHAR(20)  NOT NULL CONSTRAINT DF_RequirementFeedback_scope DEFAULT ('client')
                                          CONSTRAINT CK_RequirementFeedback_Scope CHECK (scope IN ('client', 'general')),
    received_at    DATETIME2(7)  NOT NULL CONSTRAINT DF_RequirementFeedback_received_at DEFAULT (SYSDATETIME()),
    reviewed_by    NVARCHAR(200) NULL,
    reviewed_at    DATETIME2(7)  NULL,
    CONSTRAINT CK_RequirementFeedback_Key CHECK (ref_key IS NOT NULL OR kind = 'missed')
);
GO
-- The comment's injection phrases, if any (a warning for the reviewer; comments never reach a model). Also added on
-- its own in case the table was created before the column was.
IF COL_LENGTH('dbo.RequirementFeedback', 'comment_flag') IS NULL ALTER TABLE dbo.RequirementFeedback ADD comment_flag NVARCHAR(400) NULL;
GO
IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_RequirementFeedback_Regulation_Client')
CREATE NONCLUSTERED INDEX IX_RequirementFeedback_Regulation_Client ON dbo.RequirementFeedback (regulation_id, client);
GO

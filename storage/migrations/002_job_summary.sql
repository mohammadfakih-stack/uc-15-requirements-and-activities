-- UC-15's own database, migration 002 (plan item B2, 2026-12-08): each finished analysis keeps its counts beside its
-- result (requirements, by disposition, activities needed, needs review, flagged sections, failed), so the analyses
-- list returns them without reading any result. Jobs finished before this get theirs the first time the list reads
-- them (api/app.py). Reruns harmlessly.

IF COL_LENGTH('uc15.job', 'summary') IS NULL
ALTER TABLE uc15.job ADD summary NVARCHAR(4000) NULL
    CONSTRAINT CK_job_summary_json CHECK (summary IS NULL OR ISJSON(summary) = 1);
GO

IF NOT EXISTS (SELECT 1 FROM uc15.schema_version WHERE version = 2)
INSERT INTO uc15.schema_version (version, name) VALUES (2, N'002_job_summary');
GO

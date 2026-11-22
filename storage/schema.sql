-- Generated 2026-11-20 from the database catalogue (SQL Server 16.0.1000.6, collation SQL_Latin1_General_CP1_CI_AS). Read only.
-- Referenced tables first; foreign keys at the end.

CREATE TABLE [dbo].[RequirementCategory] (
    [requirement_category_id] int IDENTITY(1,1) NOT NULL,
    [name] nvarchar(200) NOT NULL,
    CONSTRAINT [PK__Requirem__9E73135CBB9A7872] PRIMARY KEY CLUSTERED (requirement_category_id)
);

CREATE TABLE [dbo].[regulations] (
    [id] bigint IDENTITY(1,1) NOT NULL,
    [regulator] nvarchar(255) NOT NULL,
    [source_system] nvarchar(255) NOT NULL,
    [category] nvarchar(255) NOT NULL,
    [title] nvarchar(max) NULL,
    [document_url] nvarchar(max) NULL,
    [published_date] nvarchar(max) NULL,
    [reference_no] nvarchar(500) NULL,
    [department] nvarchar(max) NULL,
    [year] nvarchar(50) NULL,
    [source_page_url] nvarchar(1000) NULL,
    [extra_meta] nvarchar(max) NULL,
    [created_at] datetimeoffset(7) NOT NULL CONSTRAINT [DF_regulations_created_at] DEFAULT (sysdatetimeoffset()),
    [updated_at] datetimeoffset(7) NOT NULL CONSTRAINT [DF_regulations_updated_at] DEFAULT (sysdatetimeoffset()),
    [document_html] nvarchar(max) NULL,
    [doc_path] nvarchar(max) NULL,
    [compliancecategory_id] int NULL,
    [status] varchar(100) NULL,
    [type] varchar(255) NULL,
    [content_hash] nvarchar(32) NULL,
    [title_hash] nvarchar(50) NULL,
    [ref_key] nvarchar(500) NULL,
    CONSTRAINT [PK__regulati__3213E83F0B9C20A5] PRIMARY KEY CLUSTERED (id)
);

CREATE TABLE [dbo].[RequirementType] (
    [requirement_type_id] int IDENTITY(1,1) NOT NULL,
    [name] nvarchar(100) NOT NULL,
    CONSTRAINT [PK__Requirem__9965126B2125F18E] PRIMARY KEY CLUSTERED (requirement_type_id)
);

CREATE TABLE [dbo].[Requirement] (
    [requirement_id] int IDENTITY(1,1) NOT NULL,
    [regulation_id] bigint NOT NULL,
    [ref_key] nvarchar(500) NOT NULL,
    [title] nvarchar(500) NULL,
    [description] nvarchar(max) NULL,
    [source_reference] nvarchar(500) NULL,
    [requirement_category_id] int NULL,
    [requirement_type_id] int NULL,
    [created_on] datetime2(7) NOT NULL CONSTRAINT [DF_Requirement_created_on] DEFAULT (sysdatetime()),
    [updated_on] datetime2(7) NULL,
    [status] varchar(1) NULL,
    [source_refs] nvarchar(max) NULL,
    [actor] nvarchar(500) NULL,
    [nature] nvarchar(50) NULL,
    [condition_text] nvarchar(max) NULL,
    [cross_references] nvarchar(max) NULL,
    [disposition] nvarchar(10) NULL,
    [disposition_reason] nvarchar(1000) NULL,
    CONSTRAINT [PK__Requirem__2A73C1AD866DC914] PRIMARY KEY CLUSTERED (requirement_id),
    CONSTRAINT [UQ_Requirement_ref_key] UNIQUE NONCLUSTERED (ref_key),
    CONSTRAINT [CK_Requirement_Nature] CHECK ([nature] IS NULL OR ([nature]='informational' OR [nature]='definition' OR [nature]='discretionary' OR [nature]='conditional' OR [nature]='prohibition' OR [nature]='mandatory')),
    CONSTRAINT [CK_Requirement_Disposition] CHECK ([disposition] IS NULL OR ([disposition]='INFO' OR [disposition]='DEF' OR [disposition]='REG' OR [disposition]='COND' OR [disposition]='OBL'))
);
CREATE NONCLUSTERED INDEX [IX_Requirement_Regulation] ON [dbo].[Requirement] (regulation_id);
CREATE NONCLUSTERED INDEX [IX_Requirement_Regulation_Disposition] ON [dbo].[Requirement] (regulation_id, disposition);

CREATE TABLE [dbo].[regulation_versions] (
    [version_id] int IDENTITY(1,1) NOT NULL,
    [regulation_id] bigint NOT NULL,
    [content_html] nvarchar(max) NULL,
    [content_text] nvarchar(max) NULL,
    [content_hash] nvarchar(32) NULL,
    [updated_date] date NULL,
    [change_summary] nvarchar(500) NULL,
    [created_at] datetime2(7) NULL CONSTRAINT [DF_regulation_versions_created_at] DEFAULT (getdate()),
    [status] nvarchar(20) NOT NULL CONSTRAINT [DF_regulation_versions_status] DEFAULT ('inactive'),
    [regulator] nvarchar(255) NULL,
    CONSTRAINT [PK__cbb_regu__07A588693CDDD1D7] PRIMARY KEY CLUSTERED (version_id)
);

CREATE TABLE [dbo].[RequirementSpan] (
    [span_id] int IDENTITY(1,1) NOT NULL,
    [requirement_id] int NOT NULL,
    [introduced_in_version_id] int NOT NULL,
    [superseded_in_version_id] int NULL,
    CONSTRAINT [PK__Requirem__6859F65700A3C323] PRIMARY KEY CLUSTERED (span_id)
);
CREATE NONCLUSTERED INDEX [IX_RequirementSpan_Requirement] ON [dbo].[RequirementSpan] (requirement_id);
CREATE UNIQUE NONCLUSTERED INDEX [UQ_RequirementSpan_OneOpenSpan] ON [dbo].[RequirementSpan] (requirement_id) WHERE ([superseded_in_version_id] IS NULL);

CREATE TABLE [dbo].[Activity] (
    [activity_id] int IDENTITY(1,1) NOT NULL,
    [requirement_id] int NOT NULL,
    [ref_key] nvarchar(500) NOT NULL,
    [title] nvarchar(500) NULL,
    [description] nvarchar(max) NULL,
    [frequency] nvarchar(500) NULL,
    [priority] nvarchar(50) NULL,
    [evidence_expected] nvarchar(max) NULL,
    [frequency_type] nvarchar(20) NULL,
    [suggested_deadline] datetime2(7) NULL,
    [created_on] datetime2(7) NOT NULL CONSTRAINT [DF_Activity_created_on] DEFAULT (sysdatetime()),
    [updated_on] datetime2(7) NULL,
    [status] varchar(1) NULL,
    [suggested_activity_type] nvarchar(200) NULL,
    [suggested_department] nvarchar(255) NULL,
    CONSTRAINT [PK__Activity__482FBD6369900C36] PRIMARY KEY CLUSTERED (activity_id),
    CONSTRAINT [UQ_Activity_ref_key] UNIQUE NONCLUSTERED (ref_key),
    CONSTRAINT [CK_Activity_FrequencyType] CHECK ([frequency_type] IS NULL OR ([frequency_type]='Event-Driven' OR [frequency_type]='Recurring' OR [frequency_type]='One-Time'))
);

CREATE TABLE [dbo].[ActivitySpan] (
    [span_id] int IDENTITY(1,1) NOT NULL,
    [activity_id] int NOT NULL,
    [introduced_in_version_id] int NOT NULL,
    [superseded_in_version_id] int NULL,
    CONSTRAINT [PK__Activity__6859F6579113DE87] PRIMARY KEY CLUSTERED (span_id)
);
CREATE NONCLUSTERED INDEX [IX_ActivitySpan_Activity] ON [dbo].[ActivitySpan] (activity_id);
CREATE UNIQUE NONCLUSTERED INDEX [UQ_ActivitySpan_OneOpenSpan] ON [dbo].[ActivitySpan] (activity_id) WHERE ([superseded_in_version_id] IS NULL);

CREATE TABLE [dbo].[llm_settings] (
    [key] nvarchar(50) NOT NULL,
    [value] nvarchar(200) NOT NULL,
    [updated_at] datetime NOT NULL CONSTRAINT [DF_llm_settings_updated_at] DEFAULT (getutcdate()),
    CONSTRAINT [PK__llm_sett__DFD83CAEECE13F11] PRIMARY KEY CLUSTERED (key)
);

CREATE TABLE [dbo].[llm_usage] (
    [id] int IDENTITY(1,1) NOT NULL,
    [created_at] datetime NOT NULL CONSTRAINT [DF_llm_usage_created_at] DEFAULT (getutcdate()),
    [model] nvarchar(200) NOT NULL,
    [provider] nvarchar(100) NULL,
    [prompt_tokens] int NOT NULL CONSTRAINT [DF_llm_usage_prompt_tokens] DEFAULT ((0)),
    [completion_tokens] int NOT NULL CONSTRAINT [DF_llm_usage_completion_tokens] DEFAULT ((0)),
    [cached_tokens] int NOT NULL CONSTRAINT [DF_llm_usage_cached_tokens] DEFAULT ((0)),
    [cost_usd] decimal(18,8) NULL,
    [step] nvarchar(100) NULL,
    [regulation_id] int NULL,
    [version_id] int NULL,
    CONSTRAINT [PK__llm_usag__3213E83FA575D17D] PRIMARY KEY CLUSTERED (id)
);

CREATE TABLE [dbo].[Department] (
    [department_id] int IDENTITY(1,1) NOT NULL,
    [name] nvarchar(200) NOT NULL,
    CONSTRAINT [PK__Departme__C2232422F3922FE4] PRIMARY KEY CLUSTERED (department_id)
);

CREATE TABLE [dbo].[ActivityType] (
    [activity_type_id] int IDENTITY(1,1) NOT NULL,
    [name] nvarchar(100) NOT NULL,
    CONSTRAINT [PK__Activity__D2470C8701B9EDC1] PRIMARY KEY CLUSTERED (activity_type_id)
);

ALTER TABLE [dbo].[Requirement] ADD CONSTRAINT [FK_Requirement_Category] FOREIGN KEY (requirement_category_id) REFERENCES [dbo].[RequirementCategory] (requirement_category_id);
ALTER TABLE [dbo].[Requirement] ADD CONSTRAINT [FK_Requirement_Regulation] FOREIGN KEY (regulation_id) REFERENCES [dbo].[regulations] (id);
ALTER TABLE [dbo].[Requirement] ADD CONSTRAINT [FK_Requirement_Type] FOREIGN KEY (requirement_type_id) REFERENCES [dbo].[RequirementType] (requirement_type_id);
ALTER TABLE [dbo].[RequirementSpan] ADD CONSTRAINT [FK_RequirementSpan_IntroducedInVersion] FOREIGN KEY (introduced_in_version_id) REFERENCES [dbo].[regulation_versions] (version_id);
ALTER TABLE [dbo].[RequirementSpan] ADD CONSTRAINT [FK_RequirementSpan_Requirement] FOREIGN KEY (requirement_id) REFERENCES [dbo].[Requirement] (requirement_id);
ALTER TABLE [dbo].[RequirementSpan] ADD CONSTRAINT [FK_RequirementSpan_SupersededInVersion] FOREIGN KEY (superseded_in_version_id) REFERENCES [dbo].[regulation_versions] (version_id);
ALTER TABLE [dbo].[Activity] ADD CONSTRAINT [FK_Activity_Requirement] FOREIGN KEY (requirement_id) REFERENCES [dbo].[Requirement] (requirement_id);
ALTER TABLE [dbo].[ActivitySpan] ADD CONSTRAINT [FK_ActivitySpan_Activity] FOREIGN KEY (activity_id) REFERENCES [dbo].[Activity] (activity_id);
ALTER TABLE [dbo].[ActivitySpan] ADD CONSTRAINT [FK_ActivitySpan_IntroducedInVersion] FOREIGN KEY (introduced_in_version_id) REFERENCES [dbo].[regulation_versions] (version_id);
ALTER TABLE [dbo].[ActivitySpan] ADD CONSTRAINT [FK_ActivitySpan_SupersededInVersion] FOREIGN KEY (superseded_in_version_id) REFERENCES [dbo].[regulation_versions] (version_id);

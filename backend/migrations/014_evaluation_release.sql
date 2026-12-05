-- Step 15 Phase F: ask a model, open the reserved final test once, and build verifiable release packages.
-- New GPU job kinds share base_model_jobs with bake-offs and run in the main worker queue.
ALTER TABLE base_model_jobs DROP CONSTRAINT base_model_jobs_kind_check;
ALTER TABLE base_model_jobs ADD CONSTRAINT base_model_jobs_kind_check
    CHECK (kind IN ('import', 'bakeoff', 'ask', 'release', 'release-verify'));

-- The final-test split of a dataset version is opened once. Candidates, thresholds and decoding are
-- frozen before generation; a failed job may be retried with the same frozen protocol, never changed.
CREATE TABLE final_tests (
    id UUID PRIMARY KEY,
    sft_version_id UUID NOT NULL UNIQUE REFERENCES sft_versions(id) ON DELETE RESTRICT,
    protocol JSONB NOT NULL,
    run_id TEXT NOT NULL UNIQUE,
    frozen_by TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- A release copies everything it needs into its own folder, so it survives deletion of the run.
CREATE TABLE releases (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('building', 'ready', 'failed')),
    checkpoint_id UUID REFERENCES finetune_checkpoints(id) ON DELETE SET NULL,
    request JSONB NOT NULL,
    storage_key TEXT NOT NULL UNIQUE,
    manifest JSONB,
    verification JSONB,
    error TEXT,
    created_by TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

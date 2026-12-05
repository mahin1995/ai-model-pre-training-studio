-- Step 15 Phase E: LoRA fine-tuning runs on an imported base model and a published Q&A dataset version.
-- Workspace-level like base models. One run is queued or running at a time (it uses the GPU queue).
-- A cancelled or failed run can be resumed from its latest checkpoint; a new run can start from an adapter.
CREATE TABLE finetune_runs (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    base_model_id UUID NOT NULL REFERENCES base_models(id) ON DELETE RESTRICT,
    sft_version_id UUID NOT NULL REFERENCES sft_versions(id) ON DELETE RESTRICT,
    config JSONB NOT NULL,
    config_sha256 TEXT NOT NULL,
    lineage JSONB NOT NULL,
    storage_key TEXT NOT NULL UNIQUE,
    progress JSONB,
    result JSONB,
    error TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    cancel_requested BOOLEAN NOT NULL DEFAULT false,
    worker_id UUID,
    heartbeat_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ
);
CREATE UNIQUE INDEX finetune_runs_one_active ON finetune_runs ((true)) WHERE status IN ('queued', 'running');

-- Published checkpoints only: the child writes a staging folder and renames it; the
-- executor hashes the files and records them here. Older ones are pruned (latest two and best kept).
CREATE TABLE finetune_checkpoints (
    id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES finetune_runs(id) ON DELETE CASCADE,
    step INTEGER NOT NULL CHECK (step > 0),
    epoch DOUBLE PRECISION NOT NULL,
    train_loss DOUBLE PRECISION,
    validation_loss DOUBLE PRECISION,
    storage_key TEXT NOT NULL UNIQUE,
    manifest JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (run_id, step)
);

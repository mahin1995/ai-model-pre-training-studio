-- Background jobs started from the Fine-tuning page (Step 15): base-model imports
-- (network-bound, own worker) and bake-offs (GPU-bound, main worker queue).
CREATE TABLE base_model_jobs (
    id UUID PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('import', 'bakeoff')),
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    request JSONB NOT NULL,
    progress JSONB NOT NULL DEFAULT '{}'::jsonb,
    result JSONB,
    error TEXT,
    cancel_requested BOOLEAN NOT NULL DEFAULT false,
    worker_id UUID,
    heartbeat_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ
);
CREATE UNIQUE INDEX base_model_one_active_import ON base_model_jobs ((request->>'repoId'), (request->>'revision'))
    WHERE kind = 'import' AND status IN ('queued', 'running');
CREATE UNIQUE INDEX base_model_one_active_bakeoff ON base_model_jobs (kind)
    WHERE kind = 'bakeoff' AND status IN ('queued', 'running');
CREATE INDEX base_model_jobs_queue_idx ON base_model_jobs (kind, created_at) WHERE status = 'queued';

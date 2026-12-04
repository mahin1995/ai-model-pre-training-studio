-- Step 15 Phase D: reviewed source-grounded Q&A examples for fine-tuning a base model.
-- Workspace-level like base models. Drafts keep their original text in `draft`;
-- reviews are appended to `reviews`. Published versions are immutable files.
CREATE TABLE sft_settings (
    key TEXT PRIMARY KEY,
    value JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE sft_examples (
    id UUID PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('answered', 'insufficient')),
    question TEXT NOT NULL,
    excerpt TEXT NOT NULL,
    answer TEXT NOT NULL,
    clauses JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_label TEXT NOT NULL,
    document TEXT NOT NULL,
    family TEXT NOT NULL,
    fingerprint TEXT NOT NULL UNIQUE,
    draft JSONB NOT NULL,
    drafted_by TEXT NOT NULL,
    batch TEXT,
    status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'approved', 'rejected')),
    reviews JSONB NOT NULL DEFAULT '[]'::jsonb,
    revision INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX sft_examples_family_idx ON sft_examples (family, status);

CREATE TABLE sft_versions (
    id UUID PRIMARY KEY,
    version INTEGER NOT NULL UNIQUE,
    storage_key TEXT NOT NULL UNIQUE,
    manifest JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

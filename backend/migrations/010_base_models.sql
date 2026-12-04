-- Workspace-level pretrained base models (Step 15 Phase B). Files live under
-- <STUDIO_DATA_DIR>/base-models/<id>; the manifest records a SHA-256 per file.
CREATE TABLE base_models (
    id UUID PRIMARY KEY,
    repo_id TEXT NOT NULL,
    revision TEXT NOT NULL CHECK (revision ~ '^[0-9a-f]{40}$'),
    storage_key TEXT NOT NULL UNIQUE,
    manifest JSONB NOT NULL,
    verification JSONB NOT NULL,
    license_status TEXT NOT NULL DEFAULT 'pending' CHECK (license_status IN ('pending', 'confirmed')),
    license_confirmation JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (repo_id, revision),
    CONSTRAINT base_model_license_confirmation CHECK ((license_status = 'confirmed') = (license_confirmation IS NOT NULL))
);

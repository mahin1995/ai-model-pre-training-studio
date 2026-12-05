import type { BaseModel } from "./baseModels";

export interface ModelLookup {
  repoId: string;
  revision: string;
  license: { id: string; name: string | null; link: string | null; gated: boolean };
  modelType: string | null;
  parameters: number | null;
  downloadBytes: number;
  files: number;
  lastModified: string | null;
  supported: boolean;
  problems: string[];
}

export interface PromptSet {
  file: string;
  name?: string;
  version?: number;
  items?: number;
  answered?: number;
  insufficient?: number;
  sha256?: string;
  error?: string;
}

export type JobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export interface JobProgress {
  stage?: "starting" | "downloading" | "waiting" | "verifying" | "hashing" | "load-check" | "registering"
    | "generating" | "scoring" | "done";
  file?: string;
  doneBytes?: number;
  totalBytes?: number;
  bytesPerSecond?: number;
  note?: string;
  runId?: string;
  model?: string;
  modelIndex?: number;
  models?: number;
  itemsDone?: number;
  itemsTotal?: number;
}

export interface ImportJobRequest { repoId: string; revision: string }
export interface BakeoffJobRequest { promptSet: string; modelIds: string[]; maxNewTokens: number; runId: string | null }

interface JobBase {
  id: string;
  status: JobStatus;
  progress: JobProgress;
  error: string | null;
  cancelRequested: boolean;
  createdAt: string;
  startedAt: string | null;
  finishedAt: string | null;
}

export interface ImportJob extends JobBase { kind: "import"; request: ImportJobRequest; result: BaseModel | null }
export interface BakeoffJob extends JobBase {
  kind: "bakeoff";
  request: BakeoffJobRequest;
  result: { runId: string; models: { repoId: string; error: string | null }[]; skipped: string[] } | null;
}
export type BaseModelJob = ImportJob | BakeoffJob;

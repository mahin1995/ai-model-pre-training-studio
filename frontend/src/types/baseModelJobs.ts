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
  access?: "public" | "granted" | "needs-token" | "needs-approval";
}

export interface HuggingFaceAccount { tokenConfigured: boolean; user: string | null; error?: string }
export interface ModelSearchResult {
  repoId: string; downloads: number | null; likes: number | null; gated: boolean; parameters: number | null;
  license: string | null; modelType: string | null; lastModified: string | null; supported: boolean; problems: string[];
}
export type SearchSort = "downloads" | "likes" | "trending" | "recent";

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
    | "generating" | "scoring" | "samples" | "packaging" | "done";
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
export interface BakeoffJobRequest { promptSet: string; modelIds: string[]; adapterIds?: string[]; maxNewTokens: number; runId: string | null; finalTestId?: string }
export interface AskJobRequest { baseModelId: string | null; checkpointId: string | null; sourceLabel: string; excerpt: string; question: string; maxNewTokens: number }
export interface AskResult { model: string; output: string; outputTokens: number; hitLimit: boolean; endedWithEos: boolean | null; seconds: number; device: string | null }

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
export interface AskJob extends JobBase { kind: "ask"; request: AskJobRequest; result: AskResult | null }
export interface ReleaseBuildJob extends JobBase { kind: "release"; request: { releaseId: string }; result: Record<string, unknown> | null }
export interface ReleaseVerifyJob extends JobBase { kind: "release-verify"; request: { releaseId: string }; result: Record<string, unknown> | null }
export type ReleaseJob = ReleaseBuildJob | ReleaseVerifyJob;
export type BaseModelJob = ImportJob | BakeoffJob | AskJob | ReleaseJob;

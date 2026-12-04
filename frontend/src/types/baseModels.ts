export type LicenseUsage = "personal-study" | "research" | "organization";

export interface BaseModel {
  id: string;
  repoId: string;
  revision: string;
  architecture: {
    modelType: string;
    vocabSize: number | null;
    hiddenSize: number | null;
    layers: number | null;
    maxPositionEmbeddings: number | null;
  };
  totalBytes: number;
  fileCount: number;
  chatTemplateSha256: string;
  license: { id: string; name: string | null; link: string | null; gated: boolean };
  licenseStatus: "pending" | "confirmed";
  licenseConfirmation: { usage: LicenseUsage; note: string | null; license: string; confirmedAt: string } | null;
  verification: { loaded: boolean; device?: string; deviceName?: string; parameters?: number; seconds?: number };
  createdAt: string;
}

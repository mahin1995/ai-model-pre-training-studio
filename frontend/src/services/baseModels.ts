import { request } from "./api";
import type { BaseModel, LicenseUsage } from "../types/baseModels";

const path = (id: string) => `/base-models/${encodeURIComponent(id)}`;
export const listBaseModels = (signal?: AbortSignal) => request<BaseModel[]>("/base-models", { signal });
export const confirmBaseModelLicense = (id: string, usage: LicenseUsage, note?: string) =>
  request<BaseModel>(`${path(id)}/license`, { method: "POST", body: JSON.stringify({ acknowledged: true, usage, note: note || null }) });
export const verifyBaseModel = (id: string) =>
  request<{ id: string; filesVerified: number }>(`${path(id)}/verify`, { method: "POST", signal: AbortSignal.timeout(300000) });
export const deleteBaseModel = (id: string) => request<void>(path(id), { method: "DELETE" });

export type JobStatus =
  | "queued"
  | "processing"
  | "done"
  | "error"
  | "cancelled";
export type Mode = "single" | "compare";

export interface Job {
  id: string;
  mode: Mode;
  status: JobStatus;
  progress: number;
  current: number;
  total: number;
  error: string | null;
  eta_seconds: number | null;
  has_preview: boolean;
  download_url: string | null;
}

export interface Health {
  status: string;
  ffmpeg: boolean;
  audio_supported: boolean;
}

async function unwrap<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      /* response had no JSON body */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function getHealth(): Promise<Health> {
  return unwrap<Health>(await fetch("/api/health"));
}

export async function submitAnalysis(
  files: File[],
  mode: Mode,
  targetHeight: number,
): Promise<Job> {
  const form = new FormData();
  files.forEach((file) => form.append("files", file));
  form.append("mode", mode);
  form.append("target_height", String(targetHeight));

  return unwrap<Job>(
    await fetch("/api/analyze", { method: "POST", body: form }),
  );
}

export async function getJob(id: string): Promise<Job> {
  return unwrap<Job>(await fetch(`/api/jobs/${id}`));
}

export async function cancelJob(id: string): Promise<Job> {
  return unwrap<Job>(
    await fetch(`/api/jobs/${id}/cancel`, { method: "POST" }),
  );
}

export const downloadUrl = (id: string, save = false) =>
  save ? `/api/jobs/${id}/download?save=1` : `/api/jobs/${id}/download`;

/** Cache-busted so the browser always fetches the newest rendered frame. */
export const frameUrl = (id: string, tick: number) =>
  `/api/jobs/${id}/frame?t=${tick}`;

export function formatEta(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) return "estimating...";
  if (seconds < 5) return "almost done";
  if (seconds < 60) return `${Math.ceil(seconds)}s remaining`;
  const mins = Math.floor(seconds / 60);
  const secs = Math.ceil(seconds % 60);
  return `${mins}m ${secs}s remaining`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(0)} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}

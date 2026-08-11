export type JobStatus =
  | "queued"
  | "processing"
  | "done"
  | "error"
  | "cancelled";

export type Exercise = "handstand" | "muscleup";

export interface Job {
  id: string;
  exercise: Exercise;
  source_name: string;
  status: JobStatus;
  progress: number;
  current: number;
  total: number;
  error: string | null;
  eta_seconds: number | null;
  download_url: string | null;
}

export interface Health {
  status: string;
  ffmpeg: boolean;
  audio_supported: boolean;
  exercises?: string[];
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
  exercise: Exercise,
): Promise<Job[]> {
  const form = new FormData();
  files.forEach((file) => form.append("files", file));
  form.append("exercise", exercise);

  const body = await unwrap<{ jobs: Job[] }>(
    await fetch("/api/analyze", { method: "POST", body: form }),
  );
  return body.jobs;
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

export function isActive(job: Job): boolean {
  return job.status === "queued" || job.status === "processing";
}

export function isTerminal(job: Job): boolean {
  return (
    job.status === "done" ||
    job.status === "error" ||
    job.status === "cancelled"
  );
}

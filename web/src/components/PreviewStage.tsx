import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  Check,
  Download,
  Square,
  Sparkles,
} from "lucide-react";
import {
  downloadUrl,
  formatEta,
  isActive,
  type Job,
} from "@/lib/api";
import { cn } from "@/lib/utils";

interface Props {
  jobs: Job[];
  onReset: () => void;
  onCancel?: () => void;
  cancelling?: boolean;
}

export function PreviewStage({
  jobs,
  onReset,
  onCancel,
  cancelling,
}: Props) {
  const doneJobs = useMemo(
    () => jobs.filter((j) => j.status === "done"),
    [jobs],
  );
  const activeJobs = useMemo(() => jobs.filter(isActive), [jobs]);
  const failedJobs = useMemo(
    () => jobs.filter((j) => j.status === "error"),
    [jobs],
  );
  const allCancelled =
    jobs.length > 0 && jobs.every((j) => j.status === "cancelled");
  const allTerminal =
    jobs.length > 0 &&
    jobs.every(
      (j) =>
        j.status === "done" ||
        j.status === "error" ||
        j.status === "cancelled",
    );

  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [previewId, setPreviewId] = useState<string | null>(null);

  useEffect(() => {
    if (doneJobs.length === 0) {
      setSelected(new Set());
      setPreviewId(null);
      return;
    }
    setSelected((prev) => {
      const next = new Set<string>();
      for (const job of doneJobs) {
        if (prev.size === 0 || prev.has(job.id)) next.add(job.id);
      }
      // First time all are done: select everything
      if (prev.size === 0) {
        doneJobs.forEach((j) => next.add(j.id));
      }
      return next;
    });
    setPreviewId((prev) => {
      if (prev && doneJobs.some((j) => j.id === prev)) return prev;
      return doneJobs[0]?.id ?? null;
    });
  }, [doneJobs]);

  if (jobs.length === 0) return <EmptyStage />;

  if (allCancelled) {
    return (
      <StageShell>
        <div className="flex flex-col items-center gap-4 px-8 text-center">
          <div className="rounded-2xl bg-ink-800/80 p-3 ring-1 ring-ink-700">
            <Square className="size-6 text-ink-400" />
          </div>
          <div>
            <p className="text-base font-medium text-ink-200">
              Analysis stopped
            </p>
            <p className="mt-1 max-w-md text-sm text-ink-400">
              Nothing was saved. Pick videos and run again whenever you want.
            </p>
          </div>
          <button
            onClick={onReset}
            className="rounded-xl border border-ink-600 px-4 py-2 text-sm text-ink-200 transition-colors hover:bg-ink-800"
          >
            Analyze another
          </button>
        </div>
      </StageShell>
    );
  }

  if (allTerminal && doneJobs.length === 0 && failedJobs.length > 0) {
    return (
      <StageShell>
        <div className="flex flex-col items-center gap-4 px-8 text-center">
          <div className="rounded-2xl bg-bad/10 p-3 ring-1 ring-bad/30">
            <AlertTriangle className="size-6 text-bad" />
          </div>
          <div>
            <p className="text-base font-medium text-ink-200">
              Analysis failed
            </p>
            <p className="mt-1 max-w-md text-sm text-ink-400">
              {failedJobs[0]?.error ?? "Unknown error"}
            </p>
          </div>
          <button
            onClick={onReset}
            className="rounded-xl border border-ink-600 px-4 py-2 text-sm text-ink-200 transition-colors hover:bg-ink-800"
          >
            Try again
          </button>
        </div>
      </StageShell>
    );
  }

  if (allTerminal && doneJobs.length > 0) {
    const preview = doneJobs.find((j) => j.id === previewId) ?? doneJobs[0];
    const selectedDone = doneJobs.filter((j) => selected.has(j.id));

    const toggle = (id: string) => {
      setSelected((prev) => {
        const next = new Set(prev);
        if (next.has(id)) next.delete(id);
        else next.add(id);
        return next;
      });
    };

    return (
      <div className="flex h-full flex-col gap-4">
        <StageShell accent>
          <video
            key={preview.id}
            src={downloadUrl(preview.id)}
            controls
            autoPlay
            loop
            playsInline
            className="h-full w-full object-contain"
          />
        </StageShell>

        <div className="flex flex-col gap-3">
          <div className="flex flex-wrap items-center gap-3">
            {selectedDone.length === 1 ? (
              <a
                href={downloadUrl(selectedDone[0].id, true)}
                download
                className="group inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2.5 text-sm font-semibold text-ink-950 transition-all hover:bg-accent-dim active:scale-[0.98]"
              >
                <Download className="size-4 transition-transform group-hover:translate-y-0.5" />
                Download
              </a>
            ) : (
              <button
                type="button"
                disabled={selectedDone.length === 0}
                onClick={() => {
                  selectedDone.forEach((job, i) => {
                    window.setTimeout(() => {
                      const a = document.createElement("a");
                      a.href = downloadUrl(job.id, true);
                      a.download = "";
                      document.body.appendChild(a);
                      a.click();
                      a.remove();
                    }, i * 350);
                  });
                }}
                className={cn(
                  "group inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold transition-all",
                  selectedDone.length === 0
                    ? "cursor-not-allowed bg-ink-800 text-ink-400"
                    : "bg-accent text-ink-950 hover:bg-accent-dim active:scale-[0.98]",
                )}
              >
                <Download className="size-4" />
                Download selected ({selectedDone.length})
              </button>
            )}
            <button
              onClick={onReset}
              className="rounded-xl border border-ink-600 px-4 py-2.5 text-sm text-ink-200 transition-colors hover:bg-ink-800"
            >
              Analyze another
            </button>
            <span className="ml-auto inline-flex items-center gap-1.5 text-xs text-ink-400">
              <Sparkles className="size-3.5 text-accent" />
              {doneJobs.length} export{doneJobs.length === 1 ? "" : "s"} ready
            </span>
          </div>

          <ul className="flex flex-col gap-1.5">
            {jobs.map((job) => {
              const isDone = job.status === "done";
              const checked = selected.has(job.id);
              const isPreview = preview?.id === job.id;
              return (
                <li
                  key={job.id}
                  className={cn(
                    "flex items-center gap-3 rounded-xl px-3 py-2.5 ring-1 transition-colors",
                    isPreview
                      ? "bg-ink-800/80 ring-accent/30"
                      : "bg-ink-900/50 ring-ink-800",
                  )}
                >
                  <button
                    type="button"
                    disabled={!isDone}
                    onClick={() => isDone && toggle(job.id)}
                    className={cn(
                      "flex size-5 shrink-0 items-center justify-center rounded-md border transition-colors",
                      !isDone && "cursor-not-allowed opacity-40",
                      checked
                        ? "border-accent bg-accent text-ink-950"
                        : "border-ink-600 text-transparent",
                    )}
                    aria-label={
                      checked ? "Deselect for download" : "Select for download"
                    }
                  >
                    <Check className="size-3.5" strokeWidth={3} />
                  </button>
                  <button
                    type="button"
                    disabled={!isDone}
                    onClick={() => isDone && setPreviewId(job.id)}
                    className="min-w-0 flex-1 text-left"
                  >
                    <p className="truncate text-sm font-medium text-ink-200">
                      {job.source_name}
                    </p>
                    <p className="text-[11px] text-ink-400">
                      {job.status === "done" &&
                        `${job.total.toLocaleString()} frames · click to preview`}
                      {job.status === "error" && (job.error ?? "Failed")}
                      {job.status === "cancelled" && "Cancelled"}
                    </p>
                  </button>
                </li>
              );
            })}
          </ul>
          <p className="text-[11px] leading-relaxed text-ink-500">
            Each clip is a separate export. Download the ones you want and
            stitch them in your editor.
          </p>
        </div>
      </div>
    );
  }

  // In progress (or mixed)
  const focus =
    activeJobs.find((j) => j.status === "processing") ??
    activeJobs[0] ??
    jobs[0];
  const overallCurrent = jobs.reduce((s, j) => s + j.current, 0);
  const overallTotal = jobs.reduce((s, j) => s + (j.total || 0), 0);
  const overallPct =
    overallTotal > 0
      ? Math.min(100, (100 * overallCurrent) / overallTotal)
      : focus.progress;

  return (
    <div className="flex h-full flex-col gap-4">
      <StageShell>
        <div className="grid-backdrop absolute inset-0 opacity-40" />
        <motion.div
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          className="relative flex max-w-md flex-col items-center gap-4 px-8 text-center"
        >
          <div className="rounded-2xl bg-ink-800/80 p-3.5 ring-1 ring-ink-700">
            <Activity className="size-6 animate-pulse text-accent" />
          </div>
          <div>
            <p className="text-base font-medium text-ink-200">
              {cancelling
                ? "Stopping analysis..."
                : jobs.length > 1
                  ? `Building ${jobs.length} exports`
                  : "Building your export"}
            </p>
            <p className="mt-2 text-sm leading-relaxed text-ink-400">
              Each video is analysed on its own. The finished clips — smooth,
              full quality — will show up here so you can pick which to
              download.
            </p>
          </div>
          {focus.source_name && (
            <p className="truncate text-xs text-ink-500">
              {focus.status === "queued" ? "Queued" : "Working on"} ·{" "}
              {focus.source_name}
            </p>
          )}
        </motion.div>
      </StageShell>

      <ProgressBar
        progress={overallPct}
        current={overallCurrent}
        total={overallTotal}
        eta={focus.eta_seconds}
        label={
          cancelling
            ? "Stopping..."
            : jobs.length > 1
              ? `${doneJobs.length}/${jobs.length} done`
              : "Analyzing pose"
        }
        onCancel={onCancel}
        cancelling={cancelling}
      />

      {jobs.length > 1 && (
        <ul className="flex flex-col gap-1">
          {jobs.map((job) => (
            <li
              key={job.id}
              className="flex items-center justify-between gap-3 rounded-lg px-2 py-1.5 text-xs text-ink-400"
            >
              <span className="truncate text-ink-300">{job.source_name}</span>
              <span className="shrink-0 font-mono tabular-nums">
                {job.status === "done" && "100%"}
                {job.status === "error" && "failed"}
                {job.status === "cancelled" && "stopped"}
                {job.status === "queued" && "queued"}
                {job.status === "processing" && `${job.progress.toFixed(0)}%`}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function ProgressBar({
  progress,
  current,
  total,
  eta,
  label,
  onCancel,
  cancelling,
}: {
  progress: number;
  current: number;
  total: number;
  eta: number | null;
  label: string;
  onCancel?: () => void;
  cancelling?: boolean;
}) {
  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex items-baseline justify-between gap-4">
        <span className="text-sm font-medium text-ink-200">{label}</span>
        <span className="font-mono text-sm tabular-nums text-accent">
          {progress.toFixed(0)}%
        </span>
      </div>

      <div className="relative h-1.5 overflow-hidden rounded-full bg-ink-800">
        <motion.div
          className="animate-shimmer relative h-full overflow-hidden rounded-full bg-accent"
          initial={{ width: 0 }}
          animate={{ width: `${progress}%` }}
          transition={{ ease: "easeOut", duration: 0.4 }}
        />
      </div>

      <div className="flex items-center justify-between gap-4 text-xs text-ink-400">
        <span className="font-mono tabular-nums">
          {current.toLocaleString()} / {total.toLocaleString()} frames
        </span>
        <div className="flex items-center gap-3">
          <span>{cancelling ? "wrapping up" : formatEta(eta)}</span>
          {onCancel && (
            <button
              type="button"
              onClick={onCancel}
              disabled={cancelling}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-lg border border-ink-600 px-2.5 py-1",
                "text-ink-200 transition-colors hover:border-bad/40 hover:bg-bad/10 hover:text-bad",
                cancelling && "cursor-not-allowed opacity-50",
              )}
            >
              <Square className="size-3 fill-current" />
              Stop
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

function StageShell({
  children,
  accent,
}: {
  children: React.ReactNode;
  accent?: boolean;
}) {
  return (
    <div
      className={cn(
        "relative flex min-h-0 flex-1 items-center justify-center",
        "overflow-hidden rounded-3xl bg-ink-950 ring-1 transition-shadow duration-500",
        accent ? "glow-accent ring-transparent" : "ring-ink-700",
      )}
    >
      {children}
    </div>
  );
}

function EmptyStage() {
  return (
    <StageShell>
      <div className="grid-backdrop absolute inset-0 opacity-60" />
      <AnimatePresence>
        <motion.div
          initial={{ opacity: 0, scale: 0.97 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.4 }}
          className="relative flex flex-col items-center gap-3 px-8 text-center"
        >
          <div className="rounded-2xl bg-ink-800/80 p-3.5 ring-1 ring-ink-700">
            <Activity className="size-6 text-ink-400" />
          </div>
          <p className="text-base font-medium text-ink-300">
            Your analysis will appear here
          </p>
          <p className="max-w-xs text-sm text-balance text-ink-400">
            Upload one or more videos. Each gets its own export — pick which
            to download when they finish.
          </p>
        </motion.div>
      </AnimatePresence>
    </StageShell>
  );
}

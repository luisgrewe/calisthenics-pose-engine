import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  Download,
  Square,
  Sparkles,
} from "lucide-react";
import { downloadUrl, formatEta, frameUrl, type Job } from "@/lib/api";
import { cn } from "@/lib/utils";

const FRAME_POLL_MS = 400;

interface Props {
  job: Job | null;
  onReset: () => void;
  onCancel?: () => void;
  cancelling?: boolean;
}

export function PreviewStage({
  job,
  onReset,
  onCancel,
  cancelling,
}: Props) {
  const [tick, setTick] = useState(0);

  // Cache-busting counter that pulls a fresh rendered frame while working
  useEffect(() => {
    if (!job || (job.status !== "processing" && job.status !== "queued")) {
      return;
    }
    const id = setInterval(() => setTick((t) => t + 1), FRAME_POLL_MS);
    return () => clearInterval(id);
  }, [job?.id, job?.status]);

  if (!job) return <EmptyStage />;

  if (job.status === "cancelled") {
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
              Nothing was saved. Pick a video and run again whenever you want.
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

  if (job.status === "error") {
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
            <p className="mt-1 max-w-md text-sm text-ink-400">{job.error}</p>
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

  if (job.status === "done") {
    return (
      <div className="flex h-full flex-col gap-4">
        <StageShell accent>
          <video
            key={job.id}
            src={downloadUrl(job.id)}
            controls
            autoPlay
            loop
            playsInline
            className="h-full w-full object-contain"
          />
        </StageShell>

        <motion.div
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          className="flex flex-wrap items-center gap-3"
        >
          <a
            href={downloadUrl(job.id, true)}
            download
            className="group inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2.5 text-sm font-semibold text-ink-950 transition-all hover:bg-accent-dim active:scale-[0.98]"
          >
            <Download className="size-4 transition-transform group-hover:translate-y-0.5" />
            Download video
          </a>
          <button
            onClick={onReset}
            className="rounded-xl border border-ink-600 px-4 py-2.5 text-sm text-ink-200 transition-colors hover:bg-ink-800"
          >
            Analyze another
          </button>
          <span className="ml-auto inline-flex items-center gap-1.5 text-xs text-ink-400">
            <Sparkles className="size-3.5 text-accent" />
            {job.total} frames analyzed
          </span>
        </motion.div>
      </div>
    );
  }

  // queued / processing
  return (
    <div className="flex h-full flex-col gap-4">
      <StageShell accent>
        {job.has_preview ? (
          <img
            src={frameUrl(job.id, tick)}
            alt="Live analysis preview"
            className="h-full w-full object-contain"
          />
        ) : (
          <div className="flex flex-col items-center gap-3 text-center">
            <Activity className="size-6 animate-pulse text-accent" />
            <p className="text-sm text-ink-300">Starting the pose engine...</p>
            <p className="max-w-xs text-xs text-ink-400">
              Loading the model and decoding your video
            </p>
          </div>
        )}

        <div className="pointer-events-none absolute left-3 top-3 flex items-center gap-1.5 rounded-full bg-ink-950/80 px-2.5 py-1 text-[11px] font-medium text-accent backdrop-blur">
          <span className="relative flex size-1.5">
            <span className="absolute inline-flex size-full animate-ping rounded-full bg-accent opacity-75" />
            <span className="relative inline-flex size-1.5 rounded-full bg-accent" />
          </span>
          LIVE
        </div>
      </StageShell>

      <ProgressBar
        job={job}
        onCancel={onCancel}
        cancelling={cancelling}
      />
    </div>
  );
}

function ProgressBar({
  job,
  onCancel,
  cancelling,
}: {
  job: Job;
  onCancel?: () => void;
  cancelling?: boolean;
}) {
  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex items-baseline justify-between gap-4">
        <span className="text-sm font-medium text-ink-200">
          {cancelling
            ? "Stopping..."
            : job.status === "queued"
              ? "Queued"
              : "Analyzing pose"}
        </span>
        <span className="font-mono text-sm tabular-nums text-accent">
          {job.progress.toFixed(0)}%
        </span>
      </div>

      <div className="relative h-1.5 overflow-hidden rounded-full bg-ink-800">
        <motion.div
          className="animate-shimmer relative h-full overflow-hidden rounded-full bg-accent"
          initial={{ width: 0 }}
          animate={{ width: `${job.progress}%` }}
          transition={{ ease: "easeOut", duration: 0.4 }}
        />
      </div>

      <div className="flex items-center justify-between gap-4 text-xs text-ink-400">
        <span className="font-mono tabular-nums">
          {job.current.toLocaleString()} / {job.total.toLocaleString()} frames
        </span>
        <div className="flex items-center gap-3">
          <span>{cancelling ? "wrapping up" : formatEta(job.eta_seconds)}</span>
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
            Upload a video and watch the colour-coded skeleton render live.
          </p>
        </motion.div>
      </AnimatePresence>
    </StageShell>
  );
}

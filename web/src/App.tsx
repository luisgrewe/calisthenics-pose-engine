import { useCallback, useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import { AlertTriangle, Loader2, VolumeX, Zap } from "lucide-react";
import { Dropzone } from "@/components/Dropzone";
import { ModeToggle } from "@/components/ModeToggle";
import { PreviewStage } from "@/components/PreviewStage";
import { ResolutionSelect } from "@/components/ResolutionSelect";
import {
  cancelJob,
  getHealth,
  getJob,
  submitAnalysis,
  type Health,
  type Job,
  type Mode,
} from "@/lib/api";
import { cn } from "@/lib/utils";

const POLL_MS = 700;

export default function App() {
  const [mode, setMode] = useState<Mode>("single");
  const [fileA, setFileA] = useState<File | null>(null);
  const [fileB, setFileB] = useState<File | null>(null);
  const [height, setHeight] = useState(1080);
  const [job, setJob] = useState<Job | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<Health | null>(null);

  const pollRef = useRef<number | null>(null);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth(null));
  }, []);

  // Resolution presets differ between modes, so reset to each mode's default
  const changeMode = (next: Mode) => {
    setMode(next);
    setHeight(next === "compare" ? 1920 : 1080);
    if (next === "single") setFileB(null);
  };

  const stopPolling = useCallback(() => {
    if (pollRef.current !== null) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  useEffect(() => stopPolling, [stopPolling]);

  const isCompare = mode === "compare";
  const ready = isCompare ? Boolean(fileA && fileB) : Boolean(fileA);
  const busy =
    submitting || job?.status === "processing" || job?.status === "queued";

  const startPolling = (jobId: string) => {
    stopPolling();
    pollRef.current = window.setInterval(async () => {
      try {
        const updated = await getJob(jobId);
        setJob(updated);
        if (
          updated.status === "done" ||
          updated.status === "error" ||
          updated.status === "cancelled"
        ) {
          setCancelling(false);
          stopPolling();
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Lost connection");
        setCancelling(false);
        stopPolling();
      }
    }, POLL_MS);
  };

  const start = async () => {
    if (!ready || busy) return;
    setError(null);
    setCancelling(false);
    setSubmitting(true);
    try {
      const files = isCompare ? [fileA!, fileB!] : [fileA!];
      const created = await submitAnalysis(files, mode, height);
      setJob(created);
      startPolling(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not start analysis");
    } finally {
      setSubmitting(false);
    }
  };

  const cancel = async () => {
    if (!job || cancelling) return;
    if (job.status !== "processing" && job.status !== "queued") return;
    setCancelling(true);
    setError(null);
    try {
      const updated = await cancelJob(job.id);
      setJob(updated);
      // Keep polling until the worker observes the flag and flips to cancelled
      if (updated.status === "processing" || updated.status === "queued") {
        startPolling(job.id);
      } else {
        setCancelling(false);
        stopPolling();
      }
    } catch (err) {
      setCancelling(false);
      setError(err instanceof Error ? err.message : "Could not stop analysis");
    }
  };

  const reset = () => {
    stopPolling();
    setJob(null);
    setError(null);
    setCancelling(false);
    setFileA(null);
    setFileB(null);
  };

  return (
    <div className="relative min-h-screen">
      <Backdrop />

      <div className="relative mx-auto flex min-h-screen max-w-[1400px] flex-col px-6 py-8 lg:px-10">
        <Header health={health} />

        <main className="mt-8 grid flex-1 grid-cols-1 gap-8 lg:grid-cols-[380px_1fr] lg:gap-10">
          {/* ---------------- Controls ---------------- */}
          <motion.aside
            initial={{ opacity: 0, x: -12 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.4 }}
            className="flex flex-col gap-6 rounded-3xl border border-ink-700/70 bg-ink-900/40 p-6 backdrop-blur-sm"
          >
            <ModeToggle mode={mode} onChange={changeMode} disabled={busy} />

            <div className="flex flex-col gap-4">
              <Dropzone
                label={isCompare ? "Video A — top" : "Your video"}
                file={fileA}
                onFile={setFileA}
                disabled={busy}
              />
              {isCompare && (
                <Dropzone
                  label="Video B — bottom"
                  file={fileB}
                  onFile={setFileB}
                  disabled={busy}
                />
              )}
            </div>

            <ResolutionSelect
              value={height}
              onChange={setHeight}
              compare={isCompare}
              disabled={busy}
            />

            <button
              onClick={start}
              disabled={!ready || busy}
              className={cn(
                "group relative flex items-center justify-center gap-2 overflow-hidden",
                "rounded-2xl px-5 py-3.5 text-sm font-semibold transition-all duration-200",
                !ready || busy
                  ? "cursor-not-allowed bg-ink-800 text-ink-400"
                  : "bg-accent text-ink-950 hover:bg-accent-dim active:scale-[0.98]",
              )}
            >
              {busy ? (
                <>
                  <Loader2 className="size-4 animate-spin" />
                  Analyzing...
                </>
              ) : (
                <>
                  <Zap className="size-4" />
                  Analyze
                </>
              )}
            </button>

            {error && (
              <motion.p
                initial={{ opacity: 0, y: -4 }}
                animate={{ opacity: 1, y: 0 }}
                className="flex items-start gap-2 rounded-xl bg-bad/10 px-3 py-2.5 text-xs text-bad ring-1 ring-bad/25"
              >
                <AlertTriangle className="mt-px size-3.5 shrink-0" />
                {error}
              </motion.p>
            )}

            {health && !health.ffmpeg && (
              <p className="flex items-start gap-2 text-[11px] leading-relaxed text-ink-400">
                <VolumeX className="mt-px size-3.5 shrink-0" />
                ffmpeg not detected — exports will be silent. Install it with{" "}
                <code className="rounded bg-ink-800 px-1 font-mono text-[10px]">
                  brew install ffmpeg
                </code>
              </p>
            )}

            <p className="mt-auto text-[11px] leading-relaxed text-ink-400">
              {isCompare
                ? "Both clips are stacked into one 9:16 portrait video, sized for Instagram Reels and TikTok."
                : "The colour-coded skeleton is burned into the exported video: green means straight, red means buckling."}
            </p>
          </motion.aside>

          {/* ---------------- Stage ---------------- */}
          <motion.section
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, delay: 0.05 }}
            className="flex min-h-[560px] flex-col lg:min-h-0"
          >
            <PreviewStage
              job={job}
              onReset={reset}
              onCancel={busy ? cancel : undefined}
              cancelling={cancelling}
            />
          </motion.section>
        </main>
      </div>
    </div>
  );
}

function Header({ health }: { health: Health | null }) {
  const online = health?.status === "ok";
  return (
    <header className="flex flex-wrap items-end justify-between gap-4">
      <motion.div
        initial={{ opacity: 0, y: -8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.4 }}
      >
        <div className="flex items-center gap-2.5">
          <div className="rounded-xl bg-accent/12 p-2 ring-1 ring-accent/25">
            <Zap className="size-4 text-accent" />
          </div>
          <h1 className="text-xl font-semibold tracking-tight text-white">
            Handstand Analyzer
          </h1>
        </div>
        <p className="mt-2 max-w-xl text-sm text-balance text-ink-400">
          Frame-by-frame biomechanical feedback on your handstand — a
          colour-coded skeleton that shows exactly which joints are bending,
          rendered straight onto your video.
        </p>
      </motion.div>

      <div
        className={cn(
          "flex items-center gap-2 rounded-full px-3 py-1.5 text-[11px] font-medium ring-1",
          online
            ? "bg-accent/8 text-accent ring-accent/25"
            : "bg-bad/8 text-bad ring-bad/25",
        )}
      >
        <span
          className={cn(
            "size-1.5 rounded-full",
            online ? "bg-accent" : "bg-bad",
          )}
        />
        {online ? "Engine ready" : "Engine offline"}
      </div>
    </header>
  );
}

function Backdrop() {
  return (
    <div aria-hidden className="pointer-events-none fixed inset-0 overflow-hidden">
      <div className="grid-backdrop absolute inset-0" />
      <div className="absolute -top-40 left-1/2 h-[420px] w-[720px] -translate-x-1/2 rounded-full bg-accent/8 blur-[120px]" />
      <div className="absolute bottom-0 right-0 h-[320px] w-[520px] rounded-full bg-accent/5 blur-[120px]" />
    </div>
  );
}

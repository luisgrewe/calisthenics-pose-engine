import { useCallback, useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import { AlertTriangle, Loader2, VolumeX, Zap } from "lucide-react";
import { Dropzone } from "@/components/Dropzone";
import { ExerciseToggle } from "@/components/ExerciseToggle";
import { PreviewStage } from "@/components/PreviewStage";
import {
  cancelJob,
  getHealth,
  getJob,
  isActive,
  isTerminal,
  submitAnalysis,
  type Exercise,
  type Health,
  type Job,
} from "@/lib/api";
import { cn } from "@/lib/utils";

const POLL_MS = 700;

export default function App() {
  const [exercise, setExercise] = useState<Exercise>("handstand");
  const [files, setFiles] = useState<File[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<Health | null>(null);

  const pollRef = useRef<number | null>(null);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth(null));
  }, []);

  const stopPolling = useCallback(() => {
    if (pollRef.current !== null) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  useEffect(() => stopPolling, [stopPolling]);

  const ready = files.length > 0;
  const busy =
    submitting || jobs.some(isActive);

  const startPolling = (jobIds: string[]) => {
    stopPolling();
    pollRef.current = window.setInterval(async () => {
      try {
        const updated = await Promise.all(jobIds.map((id) => getJob(id)));
        setJobs(updated);
        if (updated.every(isTerminal)) {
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
      const created = await submitAnalysis(files, exercise);
      setJobs(created);
      startPolling(created.map((j) => j.id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not start analysis");
    } finally {
      setSubmitting(false);
    }
  };

  const cancel = async () => {
    if (cancelling) return;
    const active = jobs.filter(isActive);
    if (active.length === 0) return;
    setCancelling(true);
    setError(null);
    try {
      const updatedList = await Promise.all(
        active.map((job) => cancelJob(job.id)),
      );
      const byId = new Map(updatedList.map((j) => [j.id, j]));
      setJobs((prev) => prev.map((j) => byId.get(j.id) ?? j));
      if (updatedList.some(isActive)) {
        startPolling(jobs.map((j) => j.id));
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
    setJobs([]);
    setError(null);
    setCancelling(false);
    setFiles([]);
  };

  const hint =
    exercise === "muscleup"
      ? "Muscle-up phases (hang → pull → transition → dip → lockout) colour the skeleton. Works from side, front, or 3/4 camera angles."
      : "The colour-coded skeleton is burned into each export: green means straight, red means buckling. Upload several angles — each stays its own file.";

  return (
    <div className="relative min-h-screen">
      <Backdrop />

      <div className="relative mx-auto flex min-h-screen max-w-[1400px] flex-col px-6 py-8 lg:px-10">
        <Header health={health} exercise={exercise} />

        <main className="mt-8 grid flex-1 grid-cols-1 gap-8 lg:grid-cols-[380px_1fr] lg:gap-10">
          <motion.aside
            initial={{ opacity: 0, x: -12 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.4 }}
            className="flex flex-col gap-6 rounded-3xl border border-ink-700/70 bg-ink-900/40 p-6 backdrop-blur-sm"
          >
            <ExerciseToggle
              exercise={exercise}
              onChange={setExercise}
              disabled={busy}
            />

            <Dropzone
              label={files.length > 1 ? "Your videos" : "Your video"}
              files={files}
              onFiles={setFiles}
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
                  Analyze{files.length > 1 ? ` ${files.length}` : ""}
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
              {hint}
            </p>
          </motion.aside>

          <motion.section
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, delay: 0.05 }}
            className="flex min-h-[560px] flex-col lg:min-h-0"
          >
            <PreviewStage
              jobs={jobs}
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

function Header({
  health,
  exercise,
}: {
  health: Health | null;
  exercise: Exercise;
}) {
  const online = health?.status === "ok";
  const title =
    exercise === "muscleup" ? "Muscle-up Analyzer" : "Handstand Analyzer";
  const blurb =
    exercise === "muscleup"
      ? "Frame-by-frame feedback on your muscle-up — phase-aware skeleton colouring from hang through lockout, rendered onto your video."
      : "Frame-by-frame biomechanical feedback on your handstand — a colour-coded skeleton that shows exactly which joints are bending, rendered straight onto your video.";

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
            {title}
          </h1>
        </div>
        <p className="mt-2 max-w-xl text-sm text-balance text-ink-400">
          {blurb}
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

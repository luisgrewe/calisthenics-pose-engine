import { useCallback, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Film, UploadCloud, X } from "lucide-react";
import { cn } from "@/lib/utils";
import { formatBytes } from "@/lib/api";

const ACCEPT = ".mp4,.mov,.avi,.mkv,.m4v,.webm";

interface Props {
  label: string;
  file: File | null;
  onFile: (file: File | null) => void;
  disabled?: boolean;
}

export function Dropzone({ label, file, onFile, disabled }: Props) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const [thumb, setThumb] = useState<string | null>(null);

  const accept = useCallback(
    (next: File | null) => {
      setThumb((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return next ? URL.createObjectURL(next) : null;
      });
      onFile(next);
    },
    [onFile],
  );

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    if (disabled) return;
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) accept(dropped);
  };

  return (
    <div className="flex flex-col gap-2">
      <span className="text-[11px] font-medium uppercase tracking-[0.14em] text-ink-400">
        {label}
      </span>

      <div
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        onClick={() => !disabled && inputRef.current?.click()}
        className={cn(
          "group relative overflow-hidden rounded-2xl border border-dashed",
          "transition-all duration-200 ease-out",
          disabled
            ? "cursor-not-allowed border-ink-700 opacity-50"
            : "cursor-pointer",
          dragging
            ? "border-accent bg-accent/8 scale-[1.015]"
            : "border-ink-600 bg-ink-900/60 hover:border-ink-400 hover:bg-ink-850",
          file ? "p-3" : "p-8",
        )}
      >
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT}
          className="hidden"
          disabled={disabled}
          onChange={(e) => {
            const picked = e.target.files?.[0];
            if (picked) accept(picked);
            e.target.value = "";
          }}
        />

        <AnimatePresence mode="wait" initial={false}>
          {file ? (
            <motion.div
              key="file"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.18 }}
              className="flex items-center gap-3"
            >
              <div className="relative h-14 w-14 shrink-0 overflow-hidden rounded-xl bg-ink-800 ring-1 ring-ink-700">
                {thumb ? (
                  <video
                    src={thumb}
                    muted
                    playsInline
                    preload="metadata"
                    className="h-full w-full object-cover"
                  />
                ) : (
                  <Film className="absolute inset-0 m-auto size-5 text-ink-400" />
                )}
              </div>

              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-medium text-ink-200">
                  {file.name}
                </p>
                <p className="text-xs text-ink-400">{formatBytes(file.size)}</p>
              </div>

              {!disabled && (
                <button
                  type="button"
                  aria-label="Remove file"
                  onClick={(e) => {
                    e.stopPropagation();
                    accept(null);
                  }}
                  className="rounded-lg p-2 text-ink-400 transition-colors hover:bg-ink-700 hover:text-ink-200"
                >
                  <X className="size-4" />
                </button>
              )}
            </motion.div>
          ) : (
            <motion.div
              key="empty"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.18 }}
              className="flex flex-col items-center gap-2 text-center"
            >
              <UploadCloud
                className={cn(
                  "size-7 transition-colors",
                  dragging
                    ? "text-accent"
                    : "text-ink-400 group-hover:text-ink-300",
                )}
              />
              <p className="text-sm text-ink-300">
                Drop a video or{" "}
                <span className="font-medium text-accent">browse</span>
              </p>
              <p className="text-xs text-ink-400">MP4 · MOV · AVI · MKV</p>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}

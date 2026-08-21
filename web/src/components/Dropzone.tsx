import { useCallback, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Film, UploadCloud, X } from "lucide-react";
import { cn } from "@/lib/utils";
import { formatBytes } from "@/lib/api";

const ACCEPT = ".mp4,.mov,.avi,.mkv,.m4v,.webm";

interface Props {
  label: string;
  files: File[];
  onFiles: (files: File[]) => void;
  disabled?: boolean;
}

export function Dropzone({ label, files, onFiles, disabled }: Props) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const merge = useCallback(
    (incoming: FileList | File[]) => {
      const next = [...files];
      const seen = new Set(files.map((f) => `${f.name}:${f.size}:${f.lastModified}`));
      for (const file of Array.from(incoming)) {
        const key = `${file.name}:${file.size}:${file.lastModified}`;
        if (seen.has(key)) continue;
        seen.add(key);
        next.push(file);
      }
      onFiles(next);
    },
    [files, onFiles],
  );

  const removeAt = (index: number) => {
    onFiles(files.filter((_, i) => i !== index));
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    if (disabled) return;
    if (e.dataTransfer.files?.length) merge(e.dataTransfer.files);
  };

  return (
    <div className="flex flex-col gap-2">
      <span className="text-[11px] font-medium uppercase tracking-[0.14em] text-ink-400">
        {label}
      </span>

      <div
        role={files.length === 0 ? "button" : undefined}
        tabIndex={disabled || files.length > 0 ? -1 : 0}
        onKeyDown={(e) => {
          if (files.length === 0 && !disabled && (e.key === "Enter" || e.key === " ")) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        onClick={() => !disabled && inputRef.current?.click()}
        className={cn(
          "group relative overflow-hidden rounded-2xl border border-dashed outline-none",
          "transition-all duration-200 ease-out focus-visible:ring-2 focus-visible:ring-accent/50",
          disabled
            ? "cursor-not-allowed border-ink-700 opacity-50"
            : "cursor-pointer",
          dragging
            ? "border-accent bg-accent/8 scale-[1.015]"
            : "border-ink-600 bg-ink-900/60 hover:border-ink-400 hover:bg-ink-850",
          files.length ? "p-3" : "p-8",
        )}
      >
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT}
          multiple
          className="hidden"
          disabled={disabled}
          onChange={(e) => {
            if (e.target.files?.length) merge(e.target.files);
            e.target.value = "";
          }}
        />

        <AnimatePresence mode="wait" initial={false}>
          {files.length ? (
            <motion.div
              key="files"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.18 }}
              className="flex flex-col gap-2"
              onClick={(e) => e.stopPropagation()}
            >
              {files.map((file, index) => (
                <div
                  key={`${file.name}-${file.size}-${file.lastModified}`}
                  className="flex items-center gap-3 rounded-xl bg-ink-950/40 px-2 py-2 ring-1 ring-ink-800"
                >
                  <div className="relative flex h-11 w-11 shrink-0 items-center justify-center overflow-hidden rounded-lg bg-ink-800 ring-1 ring-ink-700">
                    <Film className="size-4 text-ink-400" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-sm font-medium text-ink-200">
                      {file.name}
                    </p>
                    <p className="text-xs text-ink-400">
                      {formatBytes(file.size)}
                    </p>
                  </div>
                  {!disabled && (
                    <button
                      type="button"
                      aria-label={`Remove ${file.name}`}
                      onClick={() => removeAt(index)}
                      className="rounded-lg p-2 text-ink-400 transition-colors hover:bg-ink-700 hover:text-ink-200"
                    >
                      <X className="size-4" />
                    </button>
                  )}
                </div>
              ))}
              {!disabled && (
                <button
                  type="button"
                  onClick={() => inputRef.current?.click()}
                  className="rounded-xl border border-dashed border-ink-700 px-3 py-2 text-xs text-ink-400 transition-colors hover:border-ink-500 hover:text-ink-300"
                >
                  Add another video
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
                Drop videos or{" "}
                <span className="font-medium text-accent">browse</span>
              </p>
              <p className="text-xs text-ink-400">
                One or more · each analysed separately · MP4 · MOV · AVI · MKV
              </p>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}

import { cn } from "@/lib/utils";

interface Option {
  value: number;
  label: string;
  hint: string;
}

const SINGLE_OPTIONS: Option[] = [
  { value: 720, label: "720p", hint: "fastest" },
  { value: 1080, label: "1080p", hint: "recommended" },
  { value: 0, label: "Original", hint: "slowest" },
];

const COMPARE_OPTIONS: Option[] = [
  { value: 1280, label: "720p", hint: "fastest" },
  { value: 1920, label: "1080p", hint: "recommended" },
  { value: 2560, label: "1440p", hint: "slowest" },
];

interface Props {
  value: number;
  onChange: (value: number) => void;
  compare: boolean;
  disabled?: boolean;
}

export function ResolutionSelect({
  value,
  onChange,
  compare,
  disabled,
}: Props) {
  const options = compare ? COMPARE_OPTIONS : SINGLE_OPTIONS;

  return (
    <div className="flex flex-col gap-2">
      <span className="text-[11px] font-medium uppercase tracking-[0.14em] text-ink-400">
        Output quality
      </span>
      <div className="grid grid-cols-3 gap-1.5">
        {options.map((opt) => {
          const active = value === opt.value;
          return (
            <button
              key={opt.value}
              disabled={disabled}
              onClick={() => onChange(opt.value)}
              className={cn(
                "rounded-xl border px-2 py-2.5 text-center transition-all duration-150",
                disabled && "cursor-not-allowed opacity-50",
                active
                  ? "border-accent/40 bg-accent/10 text-ink-200"
                  : "border-ink-700 bg-ink-900/60 text-ink-300 hover:border-ink-600 hover:bg-ink-850",
              )}
            >
              <div className="text-sm font-medium">{opt.label}</div>
              <div
                className={cn(
                  "text-[10px]",
                  active ? "text-accent" : "text-ink-400",
                )}
              >
                {opt.hint}
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}

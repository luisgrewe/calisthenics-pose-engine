import { motion } from "framer-motion";
import { ArrowUpFromLine, PersonStanding } from "lucide-react";
import type { Exercise } from "@/lib/api";
import { cn } from "@/lib/utils";

const OPTIONS = [
  {
    value: "handstand" as const,
    label: "Handstand",
    hint: "Line & lockout",
    Icon: PersonStanding,
  },
  {
    value: "muscleup" as const,
    label: "Muscle-up",
    hint: "Hang → lockout",
    Icon: ArrowUpFromLine,
  },
];

interface Props {
  exercise: Exercise;
  onChange: (exercise: Exercise) => void;
  disabled?: boolean;
}

export function ExerciseToggle({ exercise, onChange, disabled }: Props) {
  return (
    <div
      role="radiogroup"
      aria-label="Exercise"
      className="grid grid-cols-2 gap-1.5 rounded-2xl bg-ink-900/70 p-1.5 ring-1 ring-ink-700"
    >
      {OPTIONS.map(({ value, label, hint, Icon }) => {
        const active = exercise === value;
        return (
          <button
            key={value}
            role="radio"
            aria-checked={active}
            disabled={disabled}
            onClick={() => onChange(value)}
            className={cn(
              "relative rounded-xl px-3 py-2.5 text-left transition-colors",
              disabled && "cursor-not-allowed opacity-50",
              !active && !disabled && "hover:bg-ink-800",
            )}
          >
            {active && (
              <motion.div
                layoutId="exercise-pill"
                transition={{ type: "spring", stiffness: 420, damping: 34 }}
                className="absolute inset-0 rounded-xl bg-ink-700/80 ring-1 ring-ink-600"
              />
            )}
            <div className="relative flex items-center gap-2.5">
              <Icon
                className={cn(
                  "size-4 shrink-0",
                  active ? "text-accent" : "text-ink-400",
                )}
              />
              <div className="min-w-0">
                <div
                  className={cn(
                    "text-sm font-medium leading-tight",
                    active ? "text-ink-200" : "text-ink-300",
                  )}
                >
                  {label}
                </div>
                <div className="truncate text-[11px] text-ink-400">{hint}</div>
              </div>
            </div>
          </button>
        );
      })}
    </div>
  );
}

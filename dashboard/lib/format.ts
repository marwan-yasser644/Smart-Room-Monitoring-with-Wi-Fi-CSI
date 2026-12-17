import type { Label, State } from "./types";

export const LABELS: Label[] = ["empty_room", "person_still", "person_moving"];

export const LABEL_TEXT: Record<State, string> = {
  empty_room: "Empty room",
  person_still: "Person still",
  person_moving: "Person moving",
  uncertain: "Uncertain",
  unknown: "Collecting data",
};

/** CSS custom property carrying each class's categorical colour (see globals.css). */
export const LABEL_VAR: Record<Label, string> = {
  empty_room: "var(--series-1)",
  person_still: "var(--series-2)",
  person_moving: "var(--series-3)",
};

export const stateColor = (s: State): string =>
  s === "uncertain" || s === "unknown" ? "var(--text-muted)" : LABEL_VAR[s];

export const pct = (v: number | null | undefined, digits = 0): string =>
  v === null || v === undefined || Number.isNaN(v) ? "–" : `${(v * 100).toFixed(digits)}%`;

export const num = (v: number | null | undefined, digits = 3): string =>
  v === null || v === undefined ? "–" : v.toFixed(digits);

export const clock = (unix: number): string =>
  new Date(unix * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

export const duration = (seconds: number): string => {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  return m < 60 ? `${m}m ${s % 60}s` : `${Math.floor(m / 60)}h ${m % 60}m`;
};

export const prettyRecording = (id: string): string => {
  const m = id.replace(/\.csv$/, "").match(/^(.*)_(\d{8})_(\d{2})(\d{2})(\d{2})$/);
  return m ? `${LABEL_TEXT[m[1] as Label] ?? m[1]} · ${m[3]}:${m[4]}` : id;
};

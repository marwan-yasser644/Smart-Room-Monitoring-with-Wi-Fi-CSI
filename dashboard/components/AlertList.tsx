import type { Alert } from "@/lib/types";

const ICON: Record<Alert["level"], string> = { warning: "▲", notice: "●", info: "ℹ" };
const LEVEL_TEXT: Record<Alert["level"], string> = { warning: "Warning", notice: "Notice", info: "Info" };

export default function AlertList({ alerts, formatTime, empty }: {
  alerts: Alert[];
  formatTime: (t: number) => string;
  empty: string;
}) {
  if (!alerts.length) return <p className="skeleton">{empty}</p>;
  return (
    <div className="alerts">
      {alerts.map((a, i) => (
        <div key={`${a.timestamp}-${a.code}-${i}`} className={`alert ${a.level}`}>
          <span className="alert-icon" aria-label={LEVEL_TEXT[a.level]}>{ICON[a.level]}</span>
          <div>
            <strong>{a.title}</strong> <span className="muted">· {LEVEL_TEXT[a.level]}</span>
            <div className="secondary">{a.message}</div>
          </div>
          <time>{formatTime(a.timestamp)}</time>
        </div>
      ))}
    </div>
  );
}

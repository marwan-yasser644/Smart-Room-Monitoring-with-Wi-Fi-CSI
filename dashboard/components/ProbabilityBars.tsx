import { LABEL_TEXT, LABEL_VAR, LABELS, pct } from "@/lib/format";
import type { Probabilities } from "@/lib/types";

/** Horizontal bars of class probabilities with an optional threshold marker. */
export default function ProbabilityBars({ probs, threshold }: { probs: Probabilities | null; threshold?: number }) {
  return (
    <div className="pbars" role="list">
      {LABELS.map((l) => {
        const v = probs ? probs[l] : 0;
        return (
          <div className="pbar" role="listitem" key={l} aria-label={`${LABEL_TEXT[l]} ${pct(v)}`}>
            <span>{LABEL_TEXT[l]}</span>
            <div className="pbar-track">
              <div className="pbar-fill" style={{ width: `${v * 100}%`, background: LABEL_VAR[l] }} />
              {threshold !== undefined && (
                <div className="pbar-threshold" style={{ left: `${threshold * 100}%` }} title={`threshold ${pct(threshold)}`} />
              )}
            </div>
            <span className="pbar-value">{probs ? pct(v) : "–"}</span>
          </div>
        );
      })}
    </div>
  );
}

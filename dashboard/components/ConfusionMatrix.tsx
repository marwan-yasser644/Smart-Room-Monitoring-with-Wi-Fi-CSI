import { LABEL_TEXT, LABELS } from "@/lib/format";

/** Row-normalised confusion matrix; counts and row percentages are always printed. */
export default function ConfusionMatrix({ matrix, caption }: { matrix: number[][]; caption: string }) {
  return (
    <figure className="figure" style={{ margin: 0 }}>
      <div className="cm" style={{ gridTemplateColumns: "auto repeat(3, minmax(0, 1fr))" }}
           role="table" aria-label={caption}>
        <div />
        {LABELS.map((l) => <div key={l} className="cm-head" role="columnheader">pred. {LABEL_TEXT[l]}</div>)}
        {matrix.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0) || 1;
          return [
            <div key={`h${i}`} className="cm-rowhead" role="rowheader">true {LABEL_TEXT[LABELS[i]]}</div>,
            ...row.map((v, j) => {
              const share = v / total;
              return (
                <div key={`${i}-${j}`} className="cm-cell" role="cell"
                     style={{ background: `color-mix(in srgb, var(--seq-strong) ${Math.round(share * 85)}%, var(--surface-2))`,
                              color: share > 0.5 ? "#fff" : "var(--text-primary)",
                              outline: i === j ? "2px solid var(--axis)" : undefined }}>
                  <strong>{v}</strong><br /><span style={{ fontSize: "0.75rem" }}>{(share * 100).toFixed(0)}%</span>
                </div>
              );
            }),
          ];
        })}
      </div>
      <figcaption>{caption}</figcaption>
    </figure>
  );
}

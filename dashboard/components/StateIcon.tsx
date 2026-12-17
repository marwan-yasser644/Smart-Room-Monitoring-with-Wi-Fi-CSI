import type { State } from "@/lib/types";

/** Icon per room state so the state is never conveyed by colour alone. */
export default function StateIcon({ state, size = 28 }: { state: State; size?: number }) {
  const common = { width: size, height: size, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
                   strokeWidth: 2, strokeLinecap: "round" as const, strokeLinejoin: "round" as const,
                   "aria-hidden": true };
  switch (state) {
    case "empty_room":
      return (<svg {...common}><path d="M3 10.5 12 3l9 7.5" /><path d="M5 9.5V21h14V9.5" /></svg>);
    case "person_still":
      return (<svg {...common}><circle cx="12" cy="5" r="2.2" /><path d="M7 21v-5l1-5h8l1 5v5" />
        <path d="M9 11v4h6v-4" /></svg>);
    case "person_moving":
      return (<svg {...common}><circle cx="14" cy="4.5" r="2" /><path d="m9 21 3-6 3 3v3" />
        <path d="m6 12 3-4 4 1 3 4h3" /><path d="m12 15-1-6" /></svg>);
    case "uncertain":
      return (<svg {...common}><circle cx="12" cy="12" r="9" /><path d="M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.7.3-1 .9-1 1.7" />
        <circle cx="12" cy="17" r=".6" fill="currentColor" /></svg>);
    default:
      return (<svg {...common}><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></svg>);
  }
}

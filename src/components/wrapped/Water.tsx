"use client";
import { TEAL } from "./theme";

// Two full periods in the 400-wide path, so sliding the layer by half its width loops with no seam.
const WAVE = "M0 40 Q 50 10 100 40 T 200 40 T 300 40 T 400 40 V 120 H 0 Z";

/** Two wave layers drifting in opposite directions; `level` is 0 to 1 of the frame's height. */
export default function Water({ level, reduced }: { level: number; reduced: boolean }) {
  const layer = (color: string, opacity: number, anim: string, dur: string, top: number) => (
    <div style={{ position: "absolute", left: 0, top, width: "200%", height: 80, opacity, animation: reduced ? "none" : `${anim} ${dur} linear infinite` }}>
      <svg viewBox="0 0 400 120" preserveAspectRatio="none" width="100%" height="100%" aria-hidden>
        <path d={WAVE} fill={color} />
      </svg>
    </div>
  );
  return (
    <div aria-hidden style={{ position: "absolute", left: 0, right: 0, bottom: 0, height: `${Math.round(level * 100)}%`, transition: reduced ? "none" : "height 900ms ease-out", overflow: "hidden", zIndex: 0 }}>
      <div style={{ position: "absolute", left: 0, right: 0, bottom: 0, top: 50, background: TEAL[800], opacity: 0.3 }} />
      {layer(TEAL[600], 0.3, "wdriftL", "9s", 0)}
      {layer(TEAL[400], 0.22, "wdriftR", "13s", 10)}
    </div>
  );
}

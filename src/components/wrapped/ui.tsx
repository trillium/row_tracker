"use client";
import { useEffect, useState, type CSSProperties, type ReactNode } from "react";
import { AMBER, MUTED } from "./theme";

export interface SlideProps {
  stats: import("../../lib/wrapped/stats").WrappedStats;
  reduced: boolean;
}

export const NUM: CSSProperties = { fontVariantNumeric: "tabular-nums", fontWeight: 800, lineHeight: 1, color: "white" };

export function Big({ children, size = "num", color }: { children: ReactNode; size?: "num" | "word" | "year"; color?: string }) {
  const fontSize =
    size === "num" ? "clamp(96px, 28vw, 200px)" : size === "year" ? "clamp(72px, 22vw, 160px)" : "clamp(44px, 15vw, 88px)";
  return (
    <div style={{ ...NUM, fontSize, color: color ?? "white", textAlign: "center", wordBreak: "break-word" }}>{children}</div>
  );
}

export function Line({ children, color }: { children: ReactNode; color?: string }) {
  return (
    <p style={{ margin: "16px 0 0", fontSize: 20, lineHeight: 1.3, textAlign: "center", color: color ?? "#e5e7eb", maxWidth: 320 }}>
      {children}
    </p>
  );
}

export function Small({ children }: { children: ReactNode }) {
  return <p style={{ margin: "10px 0 0", fontSize: 15, textAlign: "center", color: MUTED, maxWidth: 320 }}>{children}</p>;
}

export function SlideBox({ children }: { children: ReactNode }) {
  return (
    <div
      style={{
        position: "relative",
        zIndex: 1,
        height: "100%",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        padding: "88px 24px 96px",
      }}
    >
      {children}
    </div>
  );
}

export function useCountUp(target: number, ms: number, reduced: boolean): number {
  const [v, setV] = useState(reduced ? target : 0);
  useEffect(() => {
    if (reduced) return;
    let raf = 0;
    const t0 = performance.now();
    const tick = (now: number) => {
      const p = Math.min(1, (now - t0) / ms);
      setV(Math.round(target * (1 - Math.pow(1 - p, 3))));
      if (p < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target, ms, reduced]);
  return reduced ? target : v;
}

export function fmtDate(d: string): string {
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  return `${months[Number(d.slice(5, 7)) - 1]} ${Number(d.slice(8, 10))}`;
}

/** Bars growing from the baseline in turn; the tallest one in amber. */
export function Bars({ values, labels, reduced, tallest = true }: { values: number[]; labels: string[]; reduced: boolean; tallest?: boolean }) {
  const max = Math.max(1, ...values);
  const top = values.indexOf(max);
  return (
    <div style={{ display: "flex", alignItems: "flex-end", gap: 6, height: 140, width: "100%", maxWidth: 340, marginTop: 28 }}>
      {values.map((v, i) => (
        <div key={i} style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "flex-end", height: "100%" }}>
          <div
            style={{
              width: "100%",
              height: `${Math.max(2, (v / max) * 100)}%`,
              minHeight: 3,
              borderRadius: 3,
              background: tallest && i === top ? AMBER : "#14b8a6",
              transformOrigin: "bottom",
              animation: reduced ? "none" : `wgrow 600ms ease-out ${i * 90}ms both`,
            }}
          />
          <span style={{ fontSize: 11, color: MUTED, marginTop: 4 }}>{labels[i]}</span>
        </div>
      ))}
    </div>
  );
}

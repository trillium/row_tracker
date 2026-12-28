"use client";
import { useCallback, useEffect, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import type { WrappedStats } from "../../lib/wrapped/stats";
import Water from "./Water";
import { STORY_CSS } from "./styles";
import { GROUND, TEAL } from "./theme";
import BestMonth from "./slides/BestMonth";
import BiggestDay from "./slides/BiggestDay";
import Calendar from "./slides/Calendar";
import Comeback from "./slides/Comeback";
import FavouriteDay from "./slides/FavouriteDay";
import Finale from "./slides/Finale";
import Opener from "./slides/Opener";
import Rows from "./slides/Rows";
import Streak from "./slides/Streak";
import WhenYouRow from "./slides/WhenYouRow";
import YearOverYear from "./slides/YearOverYear";

interface SlideDef {
  id: string;
  ms: number;
}

/** Slides whose condition fails are left out. */
export function slideList(s: WrappedStats): SlideDef[] {
  const list: SlideDef[] = [
    { id: "opener", ms: 7000 },
    { id: "rows", ms: 7000 },
    { id: "calendar", ms: 10000 },
  ];
  if (s.pace.comeback.rise >= 10 || s.pace.highest.pace > 0) list.push({ id: "comeback", ms: 7000 });
  if (s.longestStreak) list.push({ id: "streak", ms: 7000 });
  if (s.biggestDay.rows > 0) list.push({ id: "biggest", ms: 7000 });
  list.push({ id: "when", ms: 7000 }, { id: "weekday", ms: 7000 }, { id: "month", ms: 7000 });
  if (s.previousYear) list.push({ id: "yoy", ms: 7000 });
  list.push({ id: "finale", ms: 7000 });
  return list;
}

const REDUCE_QUERY = "(prefers-reduced-motion: reduce)";

function subscribeReduced(cb: () => void): () => void {
  if (typeof window.matchMedia !== "function") return () => {};
  const q = window.matchMedia(REDUCE_QUERY);
  q.addEventListener?.("change", cb);
  return () => q.removeEventListener?.("change", cb);
}

function useReducedMotion(): boolean {
  return useSyncExternalStore(
    subscribeReduced,
    () => typeof window.matchMedia === "function" && window.matchMedia(REDUCE_QUERY).matches,
    () => false
  );
}

const CTRL = { background: "transparent", border: 0, color: "#cbd5e1", fontSize: 13, padding: "4px 8px", cursor: "pointer" } as const;

export default function WrappedStory({ stats }: { stats: WrappedStats }) {
  const slides = slideList(stats);
  const last = slides.length - 1;
  const reduced = useReducedMotion();
  const [index, setIndex] = useState(0);
  const [started, setStarted] = useState(false);
  const [paused, setPaused] = useState(false);
  const [holding, setHolding] = useState(false);
  const holdTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const held = useRef(false);

  const go = useCallback((i: number) => setIndex(Math.max(0, Math.min(last, i))), [last]);
  const next = useCallback(() => {
    setStarted(true);
    setIndex((i) => Math.min(last, i + 1));
  }, [last]);
  const back = useCallback(() => setIndex((i) => Math.max(0, i - 1)), []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") next();
      else if (e.key === "ArrowLeft") back();
      else if (e.key === " " && !(e.target instanceof HTMLButtonElement)) {
        e.preventDefault();
        setPaused((p) => !p);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [next, back]);

  const runClock = started && !paused && !holding && !reduced;
  const id = slides[index].id;

  const press = () => {
    held.current = false;
    holdTimer.current = setTimeout(() => {
      held.current = true;
      setHolding(true);
    }, 250);
  };
  const release = (action: () => void) => {
    if (holdTimer.current) clearTimeout(holdTimer.current);
    setHolding(false);
    if (!held.current) action();
    held.current = false;
  };

  const slideProps = { stats, reduced };
  let body: ReactNode;
  switch (id) {
    case "opener": body = <Opener {...slideProps} started={started} onStart={() => { setStarted(true); setIndex(1); }} />; break;
    case "rows": body = <Rows {...slideProps} />; break;
    case "calendar": body = <Calendar {...slideProps} />; break;
    case "comeback": body = <Comeback {...slideProps} />; break;
    case "streak": body = <Streak {...slideProps} />; break;
    case "biggest": body = <BiggestDay {...slideProps} />; break;
    case "when": body = <WhenYouRow {...slideProps} />; break;
    case "weekday": body = <FavouriteDay {...slideProps} />; break;
    case "month": body = <BestMonth {...slideProps} />; break;
    case "yoy": body = <YearOverYear {...slideProps} />; break;
    default: body = <Finale {...slideProps} onReplay={() => { go(0); setStarted(false); setPaused(false); }} />;
  }

  return (
    <div role="region" aria-label={`Rowing Wrapped ${stats.year}`} style={{ position: "fixed", inset: 0, zIndex: 50, background: GROUND, display: "flex", justifyContent: "center", alignItems: "center", color: "white" }}>
      <style>{STORY_CSS}</style>
      <div style={{ position: "relative", height: "100dvh", aspectRatio: "9 / 16", maxWidth: "100vw", overflow: "hidden", background: GROUND, fontVariantNumeric: "tabular-nums" }}>
        <Water level={(index + 1) / slides.length} reduced={reduced} />
        <div key={id} style={{ position: "absolute", inset: 0, animation: reduced ? "none" : "wfade 400ms ease-out both" }}>{body}</div>

        {id !== "finale" && (
          <>
            <div aria-hidden onPointerDown={press} onPointerUp={() => release(back)} onPointerLeave={() => { if (holdTimer.current) clearTimeout(holdTimer.current); setHolding(false); }} style={{ position: "absolute", left: 0, top: 80, bottom: 0, width: "33%", zIndex: 1 }} />
            <div aria-hidden onPointerDown={press} onPointerUp={() => release(next)} onPointerLeave={() => { if (holdTimer.current) clearTimeout(holdTimer.current); setHolding(false); }} style={{ position: "absolute", left: "33%", right: 0, top: 80, bottom: 0, zIndex: 1 }} />
          </>
        )}

        <div style={{ position: "absolute", top: 0, left: 0, right: 0, zIndex: 4, padding: "12px 12px 0" }}>
          <div style={{ display: "flex", gap: 4 }} aria-hidden>
            {slides.map((s, i) => (
              <div key={s.id} style={{ flex: 1, height: 3, borderRadius: 2, background: "rgba(255,255,255,0.2)", overflow: "hidden" }}>
                {(i < index || (reduced && i <= index)) && <div style={{ height: "100%", background: TEAL[300] }} />}
                {i === index && !reduced && (
                  <div
                    onAnimationEnd={() => { if (index < last) next(); }}
                    style={{
                      height: "100%",
                      background: TEAL[300],
                      transformOrigin: "left",
                      transform: i === last ? "none" : "scaleX(0)",
                      animation: i === last ? "none" : `wfill ${s.ms}ms linear forwards`,
                      animationPlayState: runClock ? "running" : "paused",
                    }}
                  />
                )}
              </div>
            ))}
          </div>
          <div style={{ display: "flex", justifyContent: "flex-end", gap: 4, marginTop: 6 }}>
            <button type="button" style={CTRL} onClick={back}>Back</button>
            <button type="button" style={CTRL} onClick={() => setPaused((p) => !p)}>{paused ? "Play" : "Pause"}</button>
            <button type="button" style={CTRL} onClick={next}>Next</button>
          </div>
        </div>
      </div>
    </div>
  );
}

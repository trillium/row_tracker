"use client";
import { useEffect, useState } from "react";
import { Line, SlideBox, Small, fmtDate, type SlideProps } from "../ui";
import { MUTED, tealLevel } from "../theme";

export default function Calendar({ stats, reduced }: SlideProps) {
  const total = stats.daily.length;
  const [animated, setShown] = useState(0);
  const shown = reduced ? total : animated;
  useEffect(() => {
    if (reduced) return;
    let raf = 0;
    const t0 = performance.now();
    const tick = (now: number) => {
      const p = Math.min(1, (now - t0) / 6000);
      setShown(Math.round(p * total));
      if (p < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [reduced, total]);

  // Week columns of seven days, Sunday first, as the activity map draws them.
  const offset = new Date(Date.UTC(stats.year, 0, 1)).getUTCDay();
  const cols = Math.ceil((offset + total) / 7);
  const cell = 10, step = 12;
  const lastShown = Math.min(shown, stats.paceSeries.length) - 1;
  const label = lastShown >= 0 ? fmtDate(new Date(Date.UTC(stats.year, 0, 1 + lastShown)).toISOString().slice(0, 10)) : "";
  return (
    <SlideBox>
      <svg viewBox={`0 0 ${cols * step} ${7 * step}`} width="100%" role="img" aria-label={`${stats.daysRowed} days rowed in ${stats.year}`} style={{ maxWidth: 360 }}>
        {stats.daily.map((c, i) => {
          const idx = i + offset;
          const past = i < stats.paceSeries.length;
          return (
            <rect
              key={i}
              x={Math.floor(idx / 7) * step}
              y={(idx % 7) * step}
              width={cell}
              height={cell}
              rx={2}
              fill={i < shown ? (past ? tealLevel(c) : "#111827") : "#111827"}
            />
          );
        })}
      </svg>
      <div style={{ height: 22, marginTop: 12, color: MUTED, fontSize: 15, fontVariantNumeric: "tabular-nums" }}>{label}</div>
      <Line>{`${stats.daysRowed} days on the erg`}</Line>
      {stats.coveredRestDays > 0 && <Small>{`${stats.coveredRestDays} rest days paid for by extra rows.`}</Small>}
    </SlideBox>
  );
}

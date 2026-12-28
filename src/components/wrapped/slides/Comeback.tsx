"use client";
import { AMBER, EMPTY, MUTED, TEAL } from "../theme";
import { Big, Line, SlideBox, fmtDate, type SlideProps } from "../ui";

export default function Comeback({ stats, reduced }: SlideProps) {
  const { comeback: c, caughtUpDate, highest } = stats.pace;
  const series = stats.paceSeries;
  const W = 330, H = 150;
  const min = Math.min(0, ...series), max = Math.max(0, ...series);
  const x = (i: number) => (i / Math.max(1, series.length - 1)) * W;
  const y = (v: number) => 10 + (1 - (v - min) / Math.max(1, max - min)) * (H - 20);
  const d = series.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(" ");
  const idxOf = (date: string) => Math.round((Date.UTC(+date.slice(0, 4), +date.slice(5, 7) - 1, +date.slice(8, 10)) - Date.UTC(stats.year, 0, 1)) / 86400000);
  const hasComeback = c.rise >= 10;
  const dotA = hasComeback ? idxOf(c.lowDate) : idxOf(highest.date);
  const dotB = series.length - 1;
  return (
    <SlideBox>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxWidth: 340 }} role="img" aria-label="Pace through the year">
        <line x1={0} x2={W} y1={y(0)} y2={y(0)} stroke={EMPTY} strokeWidth={1} />
        <path d={d} fill="none" stroke={TEAL[400]} strokeWidth={2.5} pathLength={1} strokeDasharray={1} strokeDashoffset={reduced ? 0 : 1} style={reduced ? undefined : { animation: "wdraw 3s ease-out forwards" }} />
        <circle cx={x(dotA)} cy={y(series[dotA])} r={5} fill={hasComeback ? "#f87171" : AMBER} />
        {hasComeback && <circle cx={x(dotB)} cy={y(series[dotB])} r={5} fill={AMBER} />}
      </svg>
      {hasComeback ? (
        <>
          <div style={{ fontSize: 14, color: MUTED, marginTop: 8 }}>{`${fmtDate(c.lowDate)}: ${Math.abs(c.lowPace)} behind`}</div>
          <Big color={AMBER}>{`+${c.rise}`}</Big>
          <Line>
            {c.lowPace < 0 && caughtUpDate
              ? `From ${Math.abs(c.lowPace)} behind on ${fmtDate(c.lowDate)} to even by ${fmtDate(caughtUpDate)}`
              : `From ${Math.abs(c.lowPace)} behind on ${fmtDate(c.lowDate)} to ${c.toPace} by ${fmtDate(c.toDate)}`}
          </Line>
        </>
      ) : (
        <>
          <Big color={AMBER}>{`+${highest.pace}`}</Big>
          <Line>{`+${highest.pace} ahead on ${fmtDate(highest.date)}`}</Line>
        </>
      )}
    </SlideBox>
  );
}

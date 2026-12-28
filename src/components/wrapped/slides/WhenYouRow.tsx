"use client";
import { Big, Line, SlideBox, Small, type SlideProps } from "../ui";
import { AMBER, MUTED } from "../theme";

export default function WhenYouRow({ stats, reduced }: SlideProps) {
  const max = Math.max(1, ...stats.byHour);
  const top = stats.byHour.indexOf(max);
  return (
    <SlideBox>
      <svg viewBox="0 0 200 200" width="100%" style={{ maxWidth: 260 }} role="img" aria-label="Rows by hour of the day">
        {stats.byHour.map((v, i) => {
          const len = 8 + (v / max) * 52;
          return (
            <g key={i} transform={`rotate(${i * 15} 100 100)`}>
              <rect
                x={97}
                y={100 - 36 - len}
                width={6}
                height={len}
                rx={2}
                fill={i === top ? AMBER : "#14b8a6"}
                style={{ transformBox: "fill-box", transformOrigin: "bottom", animation: reduced ? "none" : `wgrow 500ms ease-out ${i * 70}ms both` }}
              />
            </g>
          );
        })}
        <text x={100} y={104} textAnchor="middle" fontSize={10} fill={MUTED}>midnight at top</text>
      </svg>
      <Big size="word" color={AMBER}>{stats.favouriteBlock.name}</Big>
      <Line>is when you row most.</Line>
      {stats.afterMidnightRows >= 5 && <Small>{`And ${stats.afterMidnightRows} rows after midnight.`}</Small>}
    </SlideBox>
  );
}

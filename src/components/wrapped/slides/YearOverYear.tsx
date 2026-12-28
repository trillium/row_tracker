"use client";
import { Line, SlideBox, Small, type SlideProps } from "../ui";
import { AMBER, MUTED, TEAL } from "../theme";

function Mark({ now, before }: { now: number; before: number }) {
  if (now === before) return null;
  return <span style={{ color: now > before ? TEAL[300] : AMBER, marginLeft: 6 }} aria-label={now > before ? "up" : "down"}>{now > before ? "▲" : "▼"}</span>;
}

export default function YearOverYear({ stats }: SlideProps) {
  const p = stats.previousYear!;
  const longest = stats.longestStreak?.days ?? 0;
  const rowsOf: [string, number, number][] = [
    ["Rows", p.rows, stats.rows],
    ["Days rowed", p.daysRowed, stats.daysRowed],
    ["Longest streak", p.longestStreakDays, longest],
  ];
  return (
    <SlideBox>
      <div style={{ display: "grid", gridTemplateColumns: "1fr auto auto", columnGap: 20, rowGap: 14, alignItems: "baseline", width: "100%", maxWidth: 340 }}>
        <span />
        <span style={{ color: MUTED, fontSize: 16, textAlign: "right" }}>{p.year}</span>
        <span style={{ color: "white", fontSize: 16, fontWeight: 700, textAlign: "right" }}>{stats.year}</span>
        {rowsOf.map(([label, a, b]) => (
          <div key={label} style={{ display: "contents" }}>
            <span style={{ color: "#e5e7eb", fontSize: 15 }}>{label}</span>
            <span style={{ color: MUTED, fontSize: 28, fontVariantNumeric: "tabular-nums", textAlign: "right" }}>{a}</span>
            <span style={{ color: "white", fontSize: 28, fontWeight: 800, fontVariantNumeric: "tabular-nums", textAlign: "right" }}>
              {b}
              <Mark now={b} before={a} />
            </span>
          </div>
        ))}
      </div>
      <Line>{`Year ${stats.yearsRowing} of the 365 habit.`}</Line>
      <Small>{`${stats.allTimeRows} rows since you started.`}</Small>
    </SlideBox>
  );
}

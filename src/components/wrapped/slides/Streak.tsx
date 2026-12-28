"use client";
import { Big, Line, SlideBox, Small, fmtDate, useCountUp, type SlideProps } from "../ui";
import { AMBER } from "../theme";

export default function Streak({ stats, reduced }: SlideProps) {
  const l = stats.longestStreak!;
  const n = useCountUp(l.days, 1400, reduced);
  const a = stats.activeStreak;
  const notLongest = a && a.days < l.days;
  return (
    <SlideBox>
      <Big color={AMBER}>{n}</Big>
      <Line>days without breaking the chain</Line>
      <Small>{`${fmtDate(l.start)} to ${fmtDate(l.end)}`}</Small>
      {notLongest && <Line>{`And the current one is ${a.days} days and counting.`}</Line>}
    </SlideBox>
  );
}

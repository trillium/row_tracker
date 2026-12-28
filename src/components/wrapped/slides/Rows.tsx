"use client";
import { useEffect, useState } from "react";
import { dateInZone, isLeap } from "../../../lib/wrapped/stats";
import { Big, Line, SlideBox, useCountUp, type SlideProps } from "../ui";

const ZONE = "America/Los_Angeles";

export function daysLeft(stats: SlideProps["stats"], today: string): number | null {
  const end = `${stats.year}-12-31`;
  if (today >= end) return null;
  const y = Number(today.slice(0, 4));
  if (y < stats.year) return stats.daysInYear;
  const doy = Math.round((Date.UTC(y, Number(today.slice(5, 7)) - 1, Number(today.slice(8, 10))) - Date.UTC(y, 0, 1)) / 86400000) + 1;
  return (isLeap(stats.year) ? 366 : 365) - doy;
}

export default function Rows({ stats, reduced }: SlideProps) {
  // The page is built once; the viewer's own day decides which closing line fits.
  const [today, setToday] = useState(stats.asOf);
  useEffect(() => {
    const id = setTimeout(() => setToday(dateInZone(ZONE)), 0);
    return () => clearTimeout(id);
  }, []);
  const n = useCountUp(stats.rows, 1600, reduced);
  const left = daysLeft(stats, today);
  let line: string;
  if (stats.rows >= stats.goal) line = "rows. One for every day of the year.";
  else if (left === null) line = `rows. ${stats.goal - stats.rows} short of ${stats.goal}, and a whole year of showing up.`;
  else line = `rows so far, with ${left} days to go.`;
  return (
    <SlideBox>
      <Big>{n}</Big>
      <Line>{line}</Line>
    </SlideBox>
  );
}

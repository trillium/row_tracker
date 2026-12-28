import type { WrappedStats } from "./wrapped/stats";

// Each logged row is one 5,000 m piece; the bridge's year-goal takeover counts
// km the same way (strokes.html KM_PER_ROW).
export const KM_PER_ROW = 5;

/** What the home page's link preview shows: the five numbers of the bridge's
 * year-goal takeover, plus the pace the home page reports. */
export interface PreviewNumbers {
  year: number;
  rows: number;
  goal: number;
  /** Rows minus days through the walk's last day: above 0 is ahead of pace. */
  pace: number;
  km: number;
  daysRowed: number;
  dayStreak: number;
  mostInADay: number;
  bestRowStreak: number;
}

export function previewNumbers(s: WrappedStats): PreviewNumbers {
  return {
    year: s.year,
    rows: s.rows,
    goal: s.goal,
    pace: s.pace.endPace,
    km: s.rows * KM_PER_ROW,
    daysRowed: s.daysRowed,
    dayStreak: s.activeStreak?.days ?? 0,
    mostInADay: s.biggestDay.rows,
    bestRowStreak: s.bestRowStreak,
  };
}

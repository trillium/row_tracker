// Yearly recap numbers, read from rows.txt lines only (no I/O).
//
// Dates and hours come from the timestamp's own text, never through Date():
// a build in UTC would move an evening row (…T23:30:27-08:00) to the next day.
// The streak walk ports row.sh's _streak_step (rest-day bank rule at the top of
// row.sh) and must change with it; its numbers are pinned against `row year`.

export const MONTH_NAMES = [
  "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December",
] as const;
export const WEEKDAY_NAMES = [
  "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
] as const;
export const BLOCK_NAMES = [
  "After midnight", "Early", "Morning", "Afternoon", "Evening", "Late",
] as const;
export type BlockName = (typeof BLOCK_NAMES)[number];

export interface StreakSpan {
  days: number;
  rows: number;
  start: string;
  end: string;
}

export interface WrappedStats {
  year: number;
  asOf: string;
  rows: number;
  daysRowed: number;
  daysInYear: number;
  goal: number;
  longestStreak: StreakSpan | null;
  /** Most rows in one streak, as `row`'s Highscores count them: the running
   * streak's rows after each day, so not always the longest streak's. */
  bestRowStreak: number;
  activeStreak: { days: number; rows: number; bank: number } | null;
  coveredRestDays: number;
  streakCount: number;
  pace: {
    highest: { pace: number; date: string };
    lowest: { pace: number; date: string };
    comeback: {
      rise: number;
      lowDate: string;
      lowPace: number;
      toDate: string;
      toPace: number;
    };
    caughtUpDate: string | null;
    endPace: number;
  };
  biggestDay: { rows: number; dates: string[] };
  doubleDays: number;
  byMonth: number[];
  bestMonth: { index: number; name: string; rows: number };
  byWeekday: number[];
  favouriteWeekday: { index: number; name: string; rows: number };
  byHour: number[];
  byBlock: Record<BlockName, number>;
  favouriteBlock: { name: BlockName; rows: number };
  afterMidnightRows: number;
  previousYear: { year: number; rows: number; daysRowed: number; longestStreakDays: number } | null;
  yearsRowing: number;
  allTimeRows: number;
  /** Rows per day from Jan 1; days after asOf are 0. */
  daily: number[];
  /** Pace on each day from Jan 1 through asOf. */
  paceSeries: number[];
}

const UNDATED = "??";

export function isLeap(y: number): boolean {
  return (y % 4 === 0 && y % 100 !== 0) || y % 400 === 0;
}

function dateFromParts(y: number, m: number, d: number): number {
  return Date.UTC(y, m - 1, d);
}

function dateKey(ms: number): string {
  return new Date(ms).toISOString().slice(0, 10);
}

function dayStart(year: number): number {
  return dateFromParts(year, 1, 1);
}

function dayIndex(year: number, date: string): number {
  const ms = dateFromParts(Number(date.slice(0, 4)), Number(date.slice(5, 7)), Number(date.slice(8, 10)));
  return Math.round((ms - dayStart(year)) / 86400000);
}

function weekdayMonday0(date: string): number {
  const ms = dateFromParts(Number(date.slice(0, 4)), Number(date.slice(5, 7)), Number(date.slice(8, 10)));
  return (new Date(ms).getUTCDay() + 6) % 7;
}

function isDated(line: string): boolean {
  return /^\d{4}-\d{2}-\d{2}/.test(line);
}

function datedYears(lines: string[]): number[] {
  const years = new Set<number>();
  for (const l of lines) if (isDated(l)) years.add(Number(l.slice(0, 4)));
  return [...years].sort((a, b) => a - b);
}

interface Walk {
  daily: number[];
  daysRowed: number;
  longest: StreakSpan | null;
  bestRowStreak: number;
  active: { days: number; rows: number; bank: number } | null;
  covered: number;
  streakCount: number;
  paceSeries: number[];
}

function walkYear(lines: string[], year: number, asOf: string, undated: number): Walk {
  const daysInYear = isLeap(year) ? 366 : 365;
  const daily = new Array<number>(daysInYear).fill(0);
  for (const l of lines) {
    if (!l.startsWith(`${year}-`) || !isDated(l)) continue;
    const date = l.slice(0, 10);
    if (date > asOf) continue;
    const i = dayIndex(year, date);
    if (i >= 0 && i < daysInYear) daily[i] += 1;
  }
  const last = Math.min(dayIndex(year, asOf), daysInYear - 1);
  const start = dayStart(year);

  // Mirrors row.sh _streak_step: ds day streak, rs row streak, bank rest credits.
  let ds = 0, rs = 0, bank = 0, covered = 0, streakCount = 0, daysRowed = 0, bestRs = 0;
  let streakStart = "";
  let longest: StreakSpan | null = null;
  const closeStreak = (endIdx: number) => {
    if (ds === 0) return;
    const span = { days: ds, rows: rs, start: streakStart, end: dateKey(start + endIdx * 86400000) };
    if (!longest || span.days > longest.days) longest = span;
  };
  let total = undated;
  const paceSeries: number[] = [];
  for (let i = 0; i <= last; i++) {
    const count = daily[i];
    if (count > 0) daysRowed += 1;
    total += count;
    paceSeries.push(total - (i + 1));
    if (count > 0) {
      if (ds === 0) {
        streakCount += 1;
        streakStart = dateKey(start + i * 86400000);
        ds = 1; rs = count; bank = count - 1;
      } else {
        ds += 1; rs += count; bank += count - 1;
      }
    } else if (ds > 0 && bank > 0) {
      bank -= 1; ds += 1; covered += 1;
    } else {
      closeStreak(i - 1);
      ds = 0; rs = 0; bank = 0;
    }
    if (rs > bestRs) bestRs = rs;
  }
  let active: Walk["active"] = null;
  if (ds > 0) {
    closeStreak(last);
    active = { days: ds, rows: rs, bank };
  }
  return { daily, daysRowed, longest, bestRowStreak: bestRs, active, covered, streakCount, paceSeries };
}

function undatedFor(lines: string[], year: number): number {
  const years = datedYears(lines);
  if (years[0] !== year) return 0;
  return lines.filter((l) => l.trim() === UNDATED).length;
}

export function wrappedStats(lines: string[], year: number, asOf: string): WrappedStats {
  const daysInYear = isLeap(year) ? 366 : 365;
  const undated = undatedFor(lines, year);
  const w = walkYear(lines, year, asOf, undated);
  const datedRows = w.daily.reduce((a, b) => a + b, 0);
  const rows = datedRows + undated;

  const series = w.paceSeries;
  let highest = { pace: -Infinity, date: "" };
  let lowest = { pace: Infinity, date: "" };
  series.forEach((p, i) => {
    const date = dateKey(dayStart(year) + i * 86400000);
    if (p > highest.pace) highest = { pace: p, date };
    if (p < lowest.pace) lowest = { pace: p, date };
  });

  let comeback = { rise: 0, lowDate: "", lowPace: 0, toDate: "", toPace: 0 };
  let minIdx = 0;
  for (let j = 1; j < series.length; j++) {
    if (series[j] < series[minIdx]) minIdx = j;
    const rise = series[j] - series[minIdx];
    if (rise > comeback.rise) {
      comeback = {
        rise,
        lowDate: dateKey(dayStart(year) + minIdx * 86400000),
        lowPace: series[minIdx],
        toDate: dateKey(dayStart(year) + j * 86400000),
        toPace: series[j],
      };
    }
  }
  let caughtUpDate: string | null = null;
  if (comeback.rise > 0) {
    const from = dayIndex(year, comeback.lowDate);
    for (let j = from + 1; j < series.length; j++) {
      if (series[j] >= 0) {
        caughtUpDate = dateKey(dayStart(year) + j * 86400000);
        break;
      }
    }
  }

  let biggest = 0;
  let biggestDates: string[] = [];
  let doubleDays = 0;
  const byMonth = new Array<number>(12).fill(0);
  const byWeekday = new Array<number>(7).fill(0);
  w.daily.forEach((c, i) => {
    if (c === 0) return;
    const date = dateKey(dayStart(year) + i * 86400000);
    if (c > biggest) { biggest = c; biggestDates = [date]; }
    else if (c === biggest) biggestDates.push(date);
    if (c >= 2) doubleDays += 1;
    byMonth[Number(date.slice(5, 7)) - 1] += c;
    byWeekday[weekdayMonday0(date)] += c;
  });
  byMonth[0] += undated; // undated rows sit before the first tracked date
  const argMax = (a: number[]) => a.reduce((best, v, i) => (v > a[best] ? i : best), 0);
  const bm = argMax(byMonth.map((v, i) => (i === 0 ? v - undated : v)));
  const fw = argMax(byWeekday);

  const byHour = new Array<number>(24).fill(0);
  for (const l of lines) {
    if (!l.startsWith(`${year}-`) || !isDated(l) || l.slice(0, 10) > asOf) continue;
    // 12:00:00 to 12:00:09 are placeholder times of backfilled rows, not real hours.
    if (/^.{11}12:00:0\d/.test(l)) continue;
    const h = Number(l.slice(11, 13));
    if (h >= 0 && h < 24) byHour[h] += 1;
  }
  const sum = (from: number, to: number) => byHour.slice(from, to + 1).reduce((a, b) => a + b, 0);
  const byBlock: Record<BlockName, number> = {
    "After midnight": sum(0, 4),
    Early: sum(5, 8),
    Morning: sum(9, 11),
    Afternoon: sum(12, 16),
    Evening: sum(17, 20),
    Late: sum(21, 23),
  };
  let fb: BlockName = "Afternoon";
  for (const n of BLOCK_NAMES) if (byBlock[n] > byBlock[fb]) fb = n;

  const years = datedYears(lines);
  let previousYear: WrappedStats["previousYear"] = null;
  if (years.includes(year - 1)) {
    const py = year - 1;
    const pw = walkYear(lines, py, `${py}-12-31`, undatedFor(lines, py));
    previousYear = {
      year: py,
      rows: pw.daily.reduce((a, b) => a + b, 0) + undatedFor(lines, py),
      daysRowed: pw.daysRowed,
      longestStreakDays: pw.longest?.days ?? 0,
    };
  }
  const allTimeRows = lines.filter((l) => {
    if (l.trim() === UNDATED) return true;
    return isDated(l) && Number(l.slice(0, 4)) <= year;
  }).length;

  return {
    year,
    asOf,
    rows,
    daysRowed: w.daysRowed,
    daysInYear,
    goal: daysInYear,
    longestStreak: w.longest,
    bestRowStreak: w.bestRowStreak,
    activeStreak: w.active,
    coveredRestDays: w.covered,
    streakCount: w.streakCount,
    pace: { highest, lowest, comeback, caughtUpDate, endPace: series[series.length - 1] ?? 0 },
    biggestDay: { rows: biggest, dates: biggestDates },
    doubleDays,
    byMonth,
    bestMonth: { index: bm, name: MONTH_NAMES[bm], rows: byMonth[bm] },
    byWeekday,
    favouriteWeekday: { index: fw, name: WEEKDAY_NAMES[fw], rows: byWeekday[fw] },
    byHour,
    byBlock,
    favouriteBlock: { name: fb, rows: byBlock[fb] },
    afterMidnightRows: byBlock["After midnight"],
    previousYear,
    yearsRowing: years.filter((y) => y <= year).length,
    allTimeRows,
    daily: w.daily,
    paceSeries: series,
  };
}

/** The date the page walks to: min(Dec 31, max(last dated row, build date)). */
export function walkEnd(lines: string[], year: number, buildDate: string): string {
  let lastRow = "";
  for (const l of lines) if (l.startsWith(`${year}-`) && isDated(l) && l.slice(0, 10) > lastRow) lastRow = l.slice(0, 10);
  const later = lastRow > buildDate ? lastRow : buildDate;
  const dec31 = `${year}-12-31`;
  return later < dec31 ? later : dec31;
}

export function datedYearsOf(lines: string[]): number[] {
  return datedYears(lines);
}

export function dateInZone(zone: string, now: Date = new Date()): string {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: zone, year: "numeric", month: "2-digit", day: "2-digit",
  }).formatToParts(now);
  const get = (t: string) => parts.find((p) => p.type === t)?.value ?? "";
  return `${get("year")}-${get("month")}-${get("day")}`;
}

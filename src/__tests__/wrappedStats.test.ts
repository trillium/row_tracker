// Intent: the yearly rowing recap's numbers. Streak expectations come from
// `PATH=/usr/bin:/bin:$PATH ./row.sh year 2026` and `year 2025` run on this
// fixture; the rest-day bank rule itself is owned by tests/streak_test.sh.
import { readFileSync } from "fs";
import { join } from "path";
import { wrappedStats } from "../lib/wrapped/stats";

const lines = readFileSync(
  join(process.cwd(), "src/__tests__/fixtures/rows-2026-12-27.txt"),
  "utf-8"
)
  .split("\n")
  .filter((l) => l.trim());

describe("yearly recap stats, 2026 as of 2026-12-27", () => {
  const s = wrappedStats(lines, 2026, "2026-12-27");

  test("totals and streaks match row year", () => {
    expect(s.rows).toBe(361);
    expect(s.daysRowed).toBe(228);
    expect(s.goal).toBe(365);
    expect(s.longestStreak).toEqual({
      days: 137, rows: 137, start: "2026-07-13", end: "2026-11-26",
    });
    expect(s.streakCount).toBe(11);
    expect(s.activeStreak).toEqual({ days: 30, rows: 66, bank: 36 });
    expect(s.coveredRestDays).toBe(97);
  });

  test("pace", () => {
    expect(s.pace.highest).toEqual({ pace: 22, date: "2026-03-31" });
    expect(s.pace.lowest).toEqual({ pace: -36, date: "2026-11-27" });
    expect(s.pace.comeback).toMatchObject({
      rise: 36, lowDate: "2026-11-27", toDate: "2026-12-27", toPace: 0,
    });
    expect(s.pace.caughtUpDate).toBe("2026-12-27");
    expect(s.pace.endPace).toBe(0);
  });

  test("days, months, weekdays and hours", () => {
    expect(s.bestMonth).toEqual({ index: 11, name: "December", rows: 58 });
    expect(s.biggestDay).toEqual({
      rows: 6, dates: ["2026-10-03", "2026-12-13", "2026-12-27"],
    });
    expect(s.doubleDays).toBe(82);
    expect(s.favouriteWeekday).toEqual({ index: 6, name: "Sunday", rows: 64 });
    expect(s.favouriteBlock).toEqual({ name: "Afternoon", rows: 111 });
    expect(s.afterMidnightRows).toBe(16);
    expect(s.allTimeRows).toBe(726);
    expect(s.yearsRowing).toBe(2);
  });

  test("an evening row stays on its own day when the build runs in UTC", () => {
    const prev = process.env.TZ;
    process.env.TZ = "UTC";
    try {
      const u = wrappedStats(["2026-01-01T23:30:27-08:00"], 2026, "2026-01-02");
      expect(u.daily[0]).toBe(1);
      expect(u.daily[1]).toBe(0);
      expect(u.byBlock.Late).toBe(1);
    } finally {
      if (prev === undefined) delete process.env.TZ;
      else process.env.TZ = prev;
    }
  });
});

describe("yearly recap stats, 2025 with undated rows", () => {
  const s = wrappedStats(lines, 2025, "2025-12-31");

  test("undated rows count in the total only", () => {
    expect(s.rows).toBe(365);
    expect(s.daysRowed).toBe(174);
    expect(s.longestStreak).toMatchObject({
      days: 150, start: "2025-03-10", end: "2025-08-06",
    });
    expect(s.coveredRestDays).toBe(126);
    expect(s.bestMonth).toEqual({ index: 9, name: "October", rows: 43 });
    expect(s.biggestDay).toEqual({ rows: 8, dates: ["2025-11-10"] });
    expect(s.doubleDays).toBe(93);
    expect(s.favouriteWeekday.name).toBe("Wednesday");
    expect(s.previousYear).toBeNull();
  });

  test("placeholder noon times are left out of the hours", () => {
    expect(s.byHour.reduce((a, b) => a + b, 0)).toBe(329 - 22);
  });
});

test("2026 compares with the year before", () => {
  const s = wrappedStats(lines, 2026, "2026-12-27");
  expect(s.previousYear).toEqual({
    year: 2025, rows: 365, daysRowed: 174, longestStreakDays: 150,
  });
});

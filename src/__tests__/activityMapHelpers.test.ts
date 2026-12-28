import { getYearDays } from "../lib/activityMapHelpers";

// Intent: the home page's "Activity Map (52 Weeks)" (src/components/ActivityMap.tsx) passes today's date to getYearDays,
// which returns the 52 Sunday-to-Saturday weeks ending with that date's week, as its doc in
// src/lib/activityMapHelpers.ts says. The dates are real rows from rows.txt.

// getYearDays reads dates in the runtime's time zone, so each row's wall-clock time is rebuilt as a local Date: read as
// an instant, a late-evening row falls on the next day on a machine running in UTC.
function rowAsLocalDate(row: string): Date {
    const [year, month, day, hour, minute, second] = row.slice(0, 19).split(/[-T:]/).map(Number);
    return new Date(year, month - 1, day, hour, minute, second);
}

// Tuesday, Sep 30, 2025. Its week runs Sunday Sep 28 to Saturday Oct 4; 51 weeks before Sep 28 is Sunday Oct 6, 2024.
const TUESDAY_ROW = "2025-09-30T09:27:49-07:00";

describe("getYearDays", () => {
    it("returns each day as a YYYY-MM-DD string", () => {
        const result = getYearDays(rowAsLocalDate(TUESDAY_ROW));
        expect(result.length).toBeGreaterThan(0);
        result.forEach(day => {
            expect(day).toMatch(/^\d{4}-\d{2}-\d{2}$/);
        });
    });

    it("puts the given date in the last week", () => {
        const result = getYearDays(rowAsLocalDate(TUESDAY_ROW));
        expect(result.slice(-7)).toContain("2025-09-30");
    });

    it("holds 52 whole weeks, 364 days", () => {
        const result = getYearDays(rowAsLocalDate(TUESDAY_ROW));
        expect(result).toHaveLength(364);
    });

    it("starts on the Sunday 51 weeks before the given date's week", () => {
        const result = getYearDays(rowAsLocalDate(TUESDAY_ROW));
        expect(result[0]).toBe("2024-10-06");
    });

    it("ends on the Saturday of the given date's week", () => {
        const result = getYearDays(rowAsLocalDate(TUESDAY_ROW));
        expect(result[result.length - 1]).toBe("2025-10-04");
    });

    // The window crosses both 2024-25 clock changes (Nov 3 and Mar 9); a day lost or doubled there would shift every
    // later cell of the map into the wrong weekday row.
    it("lists every day once, in calendar order", () => {
        const result = getYearDays(rowAsLocalDate(TUESDAY_ROW));
        expect(new Set(result).size).toBe(result.length);
        expect([...result].sort()).toEqual(result);
    });

    it("gives the same 52 weeks for any day of the week, and moves on the next Sunday", () => {
        const thursday = getYearDays(rowAsLocalDate("2025-10-02T13:06:39-07:00"));
        expect([thursday[0], thursday[thursday.length - 1]]).toEqual(["2024-10-06", "2025-10-04"]);

        const nextSunday = getYearDays(rowAsLocalDate("2025-10-05T23:59:40-07:00"));
        expect([nextSunday[0], nextSunday[nextSunday.length - 1]]).toEqual(["2024-10-13", "2025-10-11"]);
    });
});

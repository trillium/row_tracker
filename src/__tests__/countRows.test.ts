import { readFileSync } from "fs";
import { join } from "path";
import { countRowsInYear } from "../lib/countRows";

// The home page and its link preview show "Rows this year" for the current
// year only. They once counted every line of the log, all of 2025 and the
// undated "??" lines included, and showed 728 rows on Dec 27, 2026.
describe("countRowsInYear", () => {
  // A byte copy of rows.txt as logged through Dec 27, 2026.
  const log = readFileSync(
    join(process.cwd(), "src/__tests__/fixtures/rows-2026-12-27.txt"),
    "utf-8",
  );

  it("counts only 2026's rows on the Dec 27, 2026 log", () => {
    // 361 is row.sh's rows_for_year 2026 on this log (grep -c '^2026-').
    expect(countRowsInYear(log, 2026)).toBe(361);
  });
});

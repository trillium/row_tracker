import { readFile } from "fs/promises";
import { join } from "path";

/**
 * Rows logged in `year`: the lines of rows.txt whose timestamp starts with
 * "YYYY-", the same count as row.sh's rows_for_year.
 *
 * The year is read from the timestamp's own text, never through Date():
 * Vercel builds in UTC, which would move a row logged late on Dec 31 Pacific
 * into the next year. Undated "??" lines (rows logged without a time) belong
 * to no year here, as in row.sh.
 */
export function countRowsInYear(rowsContent: string, year: number): number {
  const prefix = `${year}-`;
  return rowsContent.split("\n").filter((line) => line.startsWith(prefix))
    .length;
}

export async function readRowsFile(): Promise<string> {
  return readFile(join(process.cwd(), "rows.txt"), "utf-8");
}

import { readFile } from "fs/promises";
import { join } from "path";
import {
  dateInZone,
  datedYearsOf,
  walkEnd,
  wrappedStats,
  type WrappedStats,
} from "./stats";

export async function readRows(): Promise<string[]> {
  const text = await readFile(join(process.cwd(), "rows.txt"), "utf-8");
  return text.split("\n").filter((l) => l.trim());
}

export async function rowingYears(): Promise<number[]> {
  return datedYearsOf(await readRows());
}

export async function loadWrapped(year: number): Promise<WrappedStats> {
  const lines = await readRows();
  const zone = (await readFile(join(process.cwd(), "timezone.txt"), "utf-8")).trim();
  return wrappedStats(lines, year, walkEnd(lines, year, dateInZone(zone)));
}

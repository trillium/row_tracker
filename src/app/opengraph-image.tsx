import { ImageResponse } from "next/og";
import { readFile } from "fs/promises";
import { join } from "path";
import { CARD, celebrationCard } from "../components/CelebrationCard";
import { cardFonts } from "../lib/cardFonts";
import { previewNumbers } from "../lib/preview";
import { readRows } from "../lib/wrapped/load";
import { dateInZone, walkEnd, wrappedStats } from "../lib/wrapped/stats";

export const alt = "Trillium's Rowing Tracker";
export const size = CARD;
export const contentType = "image/png";

export default async function Image() {
  const lines = await readRows();
  const zone = (await readFile(join(process.cwd(), "timezone.txt"), "utf-8")).trim();
  const today = dateInZone(zone);
  const year = Number(today.slice(0, 4));
  const stats = wrappedStats(lines, year, walkEnd(lines, year, today));
  return new ImageResponse(celebrationCard(previewNumbers(stats)), {
    ...size,
    fonts: await cardFonts(),
  });
}

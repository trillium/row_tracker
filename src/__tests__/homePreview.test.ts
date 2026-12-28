/**
 * @jest-environment node
 */
// Intent: the home page's link preview takes the look of the year-goal
// celebration the rowing bridge plays at the end of a row (the rower asked for
// previews "akin to the animations that happen at the end of my rows"), with
// the same numbers that celebration shows.
import { execFileSync } from "child_process";
import { readFileSync } from "fs";
import { join } from "path";
import { inflateSync } from "zlib";
import { CARD, STAGE, TICK_OFF, TICK_ON, TICK_R, celebrationCard, tickAngle } from "../components/CelebrationCard";
import { cardFonts } from "../lib/cardFonts";
import { previewNumbers } from "../lib/preview";
import { wrappedStats } from "../lib/wrapped/stats";

// A copy of rows.txt as it stood after the year's 365th row.
const lines = readFileSync(join(process.cwd(), "src/__tests__/fixtures/rows-2026-12-28.txt"), "utf-8")
  .split("\n")
  .filter((l) => l.trim());

const numbersAsOf = (date: string) => previewNumbers(wrappedStats(lines, 2026, date));

// Expected values are the bridge's own readings of this fixture:
// pm5_activity.report(lines, ts)["stats"] for the last row on or before each
// date (row_num, pace_diff, days_rowed, day_streak, most_rows_day,
// best_row_streak). The year-goal clip's goal-2026.json carries the same
// 365 rows, 1,825 km, 228, 30, 10 and 137.
describe("the preview's numbers match the bridge's", () => {
  test("on the day the 2026 goal was reached", () => {
    expect(numbersAsOf("2026-12-27")).toEqual({
      year: 2026, rows: 365, goal: 365, pace: 4, km: 1825,
      daysRowed: 228, dayStreak: 30, mostInADay: 10, bestRowStreak: 137,
    });
  });

  test("midway through the year", () => {
    expect(numbersAsOf("2026-06-29")).toEqual({
      year: 2026, rows: 155, goal: 365, pace: -25, km: 775,
      daysRowed: 124, dayStreak: 2, mostInADay: 4, bestRowStreak: 136,
    });
  });
});

// next/og's ImageResponse loads its renderer with a dynamic import() of an ES
// module, which Jest refuses without --experimental-vm-modules, and the suite
// runs without that flag. So the card is rendered by next/og in a child Node
// process; a tree of host elements survives JSON, and fonts travel as base64.
const RENDER = `
import { createRequire } from "module";
const require = createRequire(process.cwd() + "/package.json");
const { ImageResponse } = await import(require.resolve("next/dist/compiled/@vercel/og/index.node.js"));
let input = "";
for await (const chunk of process.stdin) input += chunk;
const { element, options } = JSON.parse(input);
options.fonts = options.fonts.map((f) => ({ ...f, data: Buffer.from(f.data, "base64") }));
const response = new ImageResponse(element, options);
process.stdout.write(Buffer.from(await response.arrayBuffer()));
`;

async function render(element: unknown): Promise<Buffer> {
  const fonts = (await cardFonts()).map((f) => ({ ...f, data: f.data.toString("base64") }));
  return execFileSync(process.execPath, ["--input-type=module", "-e", RENDER], {
    input: JSON.stringify({ element, options: { ...CARD, fonts } }),
    maxBuffer: 16 * 1024 * 1024,
  });
}

type Rgba = [number, number, number, number];

// Decodes the 8-bit RGBA, non-interlaced PNG that next/og's ImageResponse writes.
function decodePng(png: Buffer): { width: number; height: number; at: (x: number, y: number) => Rgba } {
  let offset = 8;
  let width = 0;
  let height = 0;
  const idat: Buffer[] = [];
  while (offset < png.length) {
    const length = png.readUInt32BE(offset);
    const type = png.toString("ascii", offset + 4, offset + 8);
    const data = png.subarray(offset + 8, offset + 8 + length);
    if (type === "IHDR") {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      expect([data[8], data[9], data[12]]).toEqual([8, 6, 0]);
    } else if (type === "IDAT") {
      idat.push(data);
    }
    offset += 12 + length;
  }
  const raw = inflateSync(Buffer.concat(idat));
  const stride = width * 4;
  const pixels = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    for (let i = 0; i < stride; i++) {
      const value = raw[y * (stride + 1) + 1 + i];
      const left = i >= 4 ? pixels[y * stride + i - 4] : 0;
      const up = y > 0 ? pixels[(y - 1) * stride + i] : 0;
      const upLeft = y > 0 && i >= 4 ? pixels[(y - 1) * stride + i - 4] : 0;
      let predictor = 0;
      if (filter === 1) predictor = left;
      else if (filter === 2) predictor = up;
      else if (filter === 3) predictor = (left + up) >> 1;
      else if (filter === 4) {
        const p = left + up - upLeft;
        const pa = Math.abs(p - left);
        const pb = Math.abs(p - up);
        const pc = Math.abs(p - upLeft);
        predictor = pa <= pb && pa <= pc ? left : pb <= pc ? up : upLeft;
      }
      pixels[y * stride + i] = (value + predictor) & 0xff;
    }
  }
  return {
    width,
    height,
    at: (x, y) => {
      const i = y * stride + x * 4;
      return [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]];
    },
  };
}

const hex = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const distance = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

// Reads the middle of each tick of the ring and counts those nearer the lit
// gold than the unlit brown.
function litTicks(png: ReturnType<typeof decodePng>, goal: number): number {
  const u = STAGE.size / 400;
  const cx = STAGE.left + STAGE.size / 2;
  const cy = CARD.height / 2;
  const r = ((TICK_R.inner + TICK_R.outer) / 2) * u;
  let lit = 0;
  for (let i = 0; i < goal; i++) {
    const a = tickAngle(i, goal);
    const px = png.at(Math.round(cx + r * Math.cos(a)), Math.round(cy + r * Math.sin(a)));
    if (distance(px, hex(TICK_ON)) < distance(px, hex(TICK_OFF))) lit++;
  }
  return lit;
}

function transparentPixels(png: ReturnType<typeof decodePng>): number {
  let n = 0;
  for (let y = 0; y < png.height; y++) for (let x = 0; x < png.width; x++) if (png.at(x, y)[3] !== 255) n++;
  return n;
}

describe("the preview picture", () => {
  test.each([
    ["once the goal is reached", "2026-12-27", 365],
    ["midway through the year", "2026-06-29", 155],
  ])("%s: an opaque 1200 x 630 picture whose ring lights one tick per row", async (_name, date, rows) => {
    const png = decodePng(await render(celebrationCard(numbersAsOf(date))));
    expect([png.width, png.height]).toEqual([1200, 630]);
    expect(transparentPixels(png)).toBe(0);
    expect(litTicks(png, 365)).toBe(rows);
  });
});

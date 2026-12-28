import { readFile } from "fs/promises";
import { join } from "path";

// next/og ships only a regular Noto Sans, and the celebration's numbers and
// title are heavy (800 and 900, as strokes.html sets them). These are Inter
// (SIL OFL, src/assets/fonts/OFL.txt) as Google Fonts serves it cut to Latin
// letters, digits and common punctuation; any other character falls back to
// Noto Sans.
const WEIGHTS = [400, 700, 800, 900] as const;

export async function cardFonts() {
  return Promise.all(
    WEIGHTS.map(async (weight) => ({
      name: "Inter",
      data: await readFile(join(process.cwd(), "src/assets/fonts", `inter-${weight}.ttf`)),
      weight,
      style: "normal" as const,
    })),
  );
}

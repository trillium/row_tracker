/**
 * @jest-environment node
 */
import { execFileSync } from "child_process";
import { inflateSync } from "zlib";
import Image, { size } from "../app/opengraph-image";

// The home page's link preview once drew its bordered box with a 32 px margin
// beside width and height 100%: the box ran off the right and bottom edges,
// cutting off that half of the green or red border, and a transparent strip
// showed at the top and left. The preview must show the whole border inside an
// opaque picture.

// next/og's ImageResponse loads its renderer with a dynamic import() of an ES
// module, which Jest refuses without --experimental-vm-modules, and the suite
// runs without that flag. So the stand-in only keeps the arguments Image()
// passes, and renderInNode hands them to the renderer next/og forwards them to.
jest.mock("next/og", () => ({
  ImageResponse: class {
    constructor(
      readonly element: unknown,
      readonly options: unknown,
    ) {}
  },
}));

const RENDER = `
import { createRequire } from "module";
const require = createRequire(process.cwd() + "/package.json");
const { ImageResponse } = await import(
  require.resolve("next/dist/compiled/@vercel/og/index.node.js")
);
let input = "";
for await (const chunk of process.stdin) input += chunk;
const { element, options } = JSON.parse(input);
const response = new ImageResponse(element, options);
process.stdout.write(Buffer.from(await response.arrayBuffer()));
`;

// A JSX element survives JSON: the renderer reads only its type and props.
function renderInNode(args: { element: unknown; options: unknown }): Buffer {
  return execFileSync(process.execPath, ["--input-type=module", "-e", RENDER], {
    input: JSON.stringify(args),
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

// The border is #22c55e when the rower is on pace and #ef4444 when behind.
const isBorder = ([r, g, b, a]: Rgba) =>
  (r === 0x22 && g === 0xc5 && b === 0x5e && a === 255) ||
  (r === 0xef && g === 0x44 && b === 0x44 && a === 255);

// Walks inward from one edge along a line and returns the first run of
// border-coloured pixels it meets, as [first step, length].
function borderRunFromEdge(pixelAt: (step: number) => Rgba, steps: number): [number, number] | null {
  for (let step = 0; step < steps; step++) {
    if (isBorder(pixelAt(step))) {
      let length = 0;
      while (step + length < steps && isBorder(pixelAt(step + length))) length++;
      return [step, length];
    }
  }
  return null;
}

describe("home page link preview picture", () => {
  // Image() reads the real timezone.txt and rows.txt. They set the numbers and
  // the border's colour, not where the border sits, so either colour passes.
  let png: ReturnType<typeof decodePng>;

  beforeAll(async () => {
    const args = (await Image()) as unknown as {
      element: unknown;
      options: unknown;
    };
    png = decodePng(renderInNode(args));
  });

  it("is 1200 x 630 with no transparent pixel", () => {
    expect([png.width, png.height]).toEqual([size.width, size.height]);
    let transparent = 0;
    for (let y = 0; y < png.height; y++) {
      for (let x = 0; x < png.width; x++) {
        if (png.at(x, y)[3] !== 255) transparent++;
      }
    }
    expect(transparent).toBe(0);
  });

  it("shows the 8 px border whole on all four sides", () => {
    const midX = Math.floor(png.width / 2);
    const midY = Math.floor(png.height / 2);
    const sides = {
      left: borderRunFromEdge((s) => png.at(s, midY), midX),
      right: borderRunFromEdge((s) => png.at(png.width - 1 - s, midY), midX),
      top: borderRunFromEdge((s) => png.at(midX, s), midY),
      bottom: borderRunFromEdge((s) => png.at(midX, png.height - 1 - s), midY),
    };
    for (const run of Object.values(sides)) {
      expect(run).not.toBeNull();
      expect(run![1]).toBe(8);
    }
  });
});

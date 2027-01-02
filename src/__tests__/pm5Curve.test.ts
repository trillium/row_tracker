// Adapted from pm5-force-logger's web/tests/curve.test.js and web/tests/decode.test.js by
// Jonathan Shock, https://github.com/jonstraveladventures/pm5-force-logger, MIT License.
// See src/lib/pm5/LICENSE-pm5-force-logger.
import { ForceCurve } from "../lib/pm5/forceCurve";
import { savgol, smoothed, metrics, trim, channelFor, firstCurve, noCurveText, parabolaR2, resample, NO_CURVES_AFTER } from "../lib/pm5/curve";

function prng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(r() || 1e-9)) * Math.cos(2 * Math.PI * r());

/** A flat-topped stroke of n points peaking near 110 lbf; optionally a dip on the rise. */
function stroke(n = 45, { dipAt = null as number | null, dipDepth = 0, dipWidth = 2, noise = 0, seed = 1 } = {}) {
  const r = prng(seed),
    out: number[] = [];
  for (let i = 0; i < n; i++) {
    const x = i / (n - 1);
    let f = 110 * Math.min(1, x / 0.12) * (x < 0.7 ? 1 : Math.max(0, 1 - (x - 0.7) / 0.3) ** 1.3);
    if (dipAt != null) f -= dipDepth * 110 * Math.exp(-((((x - dipAt) * n) / dipWidth) ** 2));
    out.push(Math.max(0, Math.round(f + noise * 110 * gauss(r))));
  }
  return [0, ...out.map((v) => v || 1), 0];
}

describe("ForceCurve packet joiner", () => {
  test("reassembles a curve across packets and restarts at sequence 0", () => {
    const le = (v: number) => [v & 0xff, v >> 8];
    const points = Array.from({ length: 20 }, (_, i) => 10 * i);
    const chunks = [points.slice(0, 9), points.slice(9, 18), points.slice(18)];
    const packets = chunks.map((c, seq) => Uint8Array.from([(3 << 4) | c.length, seq, ...c.flatMap(le)]));
    const fc = new ForceCurve();
    expect(fc.add(packets[1])).toBeNull(); // joined mid-curve: nothing until a sequence 0
    expect(fc.add(packets[0])).toBeNull();
    expect(fc.add(packets[1])).toBeNull();
    expect(fc.add(packets[2])).toEqual(points);
    expect(fc.add(packets[0])).toBeNull();
    expect(fc.add(packets[0])).toBeNull(); // a fresh sequence 0 restarts the curve
  });

  test("ignores packets too short to carry a header", () => {
    expect(new ForceCurve().add(Uint8Array.from([0x10]))).toBeNull();
  });
});

describe("force curve maths", () => {
  test("trim drops the zeros at each end", () => {
    expect(trim([0, 0, 5, 9, 4, 0])).toEqual([5, 9, 4]);
    expect(trim([0, 3, 0])).toBeNull();
  });

  test("resample gives 101 points from first to last", () => {
    const r = resample([0, 10, 20]);
    expect(r).toHaveLength(101);
    expect(r[0]).toBe(0);
    expect(r[50]).toBeCloseTo(10);
    expect(r[100]).toBe(20);
  });

  test("a parabola scores R² of 1", () => {
    const p = Array.from({ length: 101 }, (_, i) => { const x = i / 100; return 4 * x * (1 - x); });
    expect(parabolaR2(p)).toBeCloseTo(1, 9);
  });

  test("metrics finds the peak and a dip on the way up to it", () => {
    // Dips are counted only before the peak: force passes half of peak, falls by 15% of peak, then climbs on.
    const dipped = [0, 10, 30, 50, 70, 60, 55, 75, 90, 100, 95, 70, 40, 10, 0];
    const m = metrics(dipped)!;
    expect(m.fmax).toBeGreaterThan(99); // resampling to 101 points can shave the peak slightly
    expect(m.a100).toBeGreaterThan(50);
    expect(m.dips).toBe(1);
    expect(metrics([0, 10, 30, 50, 70, 85, 95, 100, 95, 70, 40, 10, 0])!.dips).toBe(0);
  });

  test("smoothing leaves a parabola exactly as it was, away from the ends", () => {
    const p = Array.from({ length: 30 }, (_, i) => 50 + 3 * i - 0.1 * i * i);
    const q = savgol(p);
    for (let i = 2; i < 28; i++) expect(Math.abs(q[i] - p[i])).toBeLessThan(1e-9);
  });

  test("with smoothing off, the curve is untouched", () => {
    const p = stroke(45, { noise: 0.025 });
    expect(smoothed(p, false)).toBe(p);
    expect(smoothed(null, true)).toBeNull();
  });

  test("with noise like the PM5's, smoothing removes nearly all false dips and keeps the real ones", () => {
    let rawFalse = 0, smFalse = 0, rawReal = 0, smReal = 0;
    for (let seed = 1; seed <= 400; seed++) {
      const clean = stroke(45, { noise: 0.025, seed });
      const dipped = stroke(45, { dipAt: 0.3, dipDepth: 0.15, dipWidth: 3, noise: 0.025, seed });
      rawFalse += +(metrics(clean)!.dips > 0); smFalse += +(metrics(smoothed(clean, true))!.dips > 0);
      rawReal += +(metrics(dipped)!.dips > 0); smReal += +(metrics(smoothed(dipped, true))!.dips > 0);
    }
    expect(smFalse).toBeLessThanOrEqual(rawFalse * 0.2);
    expect(smReal).toBeGreaterThanOrEqual(rawReal * 0.97);
  });

  test("smoothing keeps the stroke's length", () => {
    const p = stroke(45, { noise: 0.025 });
    expect(smoothed(p, true)).toHaveLength(trim(p)!.length);
  });

  test("a PM5 that sends only force against time gets that channel", () => {
    const curve = [0, 12, 40, 66, 70, 52, 20, 0];
    const older = { force_curve: curve }, both = { force_curve: curve, force_curve_v2: curve }, none = { force_curve: [0, 0] };
    expect(channelFor([])).toBe("force_curve_v2");
    expect(channelFor([older])).toBe("force_curve_v2"); // its 0x0043 curve may still be arriving
    expect(channelFor([older, older])).toBe("force_curve");
    expect(channelFor(new Map([[1, none], [2, older], [3, older]]).values())).toBe("force_curve");
    expect(channelFor([older, older, both])).toBe("force_curve_v2");
  });

  test("curves fetched by command are used when the PM5 sends neither curve channel", () => {
    const curve = [0, 12, 40, 66, 70, 52, 20, 0];
    const cmd = { force_curve_cmd: curve }, older = { force_curve: curve, force_curve_cmd: curve };
    expect(channelFor([cmd])).toBe("force_curve_cmd");
    expect(channelFor([older, older])).toBe("force_curve");
    expect(firstCurve(cmd)).toBe(curve);
  });

  test("noCurveText says why there is no curve", () => {
    const bare = {}, curve = [0, 12, 40, 66, 70, 52, 20, 0];
    expect(noCurveText([], "force_curve")).toBe("waiting for the first stroke…");
    expect(noCurveText([bare, bare], "force_curve")).toBe("waiting for the first force curve…");
    expect(noCurveText(Array(NO_CURVES_AFTER).fill(bare), "force_curve_v2")).toBe("this PM5 isn't sending force curves");
    expect(noCurveText([bare, bare, bare, { force_curve: curve }], "force_curve_v2")).toMatch(/choose another channel/);
    expect(noCurveText([bare, { force_curve_cmd: curve }], "force_curve_cmd")).toBeNull();
  });
});

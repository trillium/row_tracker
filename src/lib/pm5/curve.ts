// Adapted from pm5-force-logger (web/curve.js) by Jonathan Shock,
// https://github.com/jonstraveladventures/pm5-force-logger, MIT License.
// See ./LICENSE-pm5-force-logger. Ported to TypeScript; the logic is unchanged.
//
// The force-curve maths: trimming, resampling to 101 points, the shape measures, the parabola
// fit, and optional Savitzky-Golay smoothing.

/** Concept2 sends one force-curve point per 3.5/3 of an inch of handle travel on the distance
 *  channel (0x0043), which is 2.96 cm (Ryan Farrell, Concept2, September 2026). */
export const CM_PER_POINT = (3.5 / 3) * 2.54;

/** The force-curve channels, newest first: force against handle travel (0x0043), force against
 *  time (0x003D), and force against time fetched by CSAFE command (0x6B, for a PM5 that sends
 *  neither). */
export const CHANNELS = ["force_curve_v2", "force_curve", "force_curve_cmd"] as const;
export type CurveChannel = (typeof CHANNELS)[number];
export type StrokeCurves = Partial<Record<CurveChannel, number[] | null>>;

/** Strokes with no curve on any channel after which the PM5 is taken not to be sending them. */
export const NO_CURVES_AFTER = 4;

/** The curve without the zero (or negative) readings at each end, or null if under 3 points. */
export function trim(p: number[] | null | undefined): number[] | null {
  if (!p || p.length < 3) return null;
  let a = 0,
    b = p.length - 1;
  while (a < b && p[a] <= 0) a++;
  while (b > a && p[b] <= 0) b--;
  return b - a >= 2 ? p.slice(a, b + 1) : null;
}

/** A stroke's curve on the newest channel that has one, or undefined. */
export function firstCurve(s: StrokeCurves): number[] | null | undefined {
  const k = CHANNELS.find((c) => trim(s[c]));
  return k ? s[k] : undefined;
}

/** The force-curve channel to draw for these strokes: force against handle travel (0x0043),
 *  unless at least two strokes carry force against time (0x003D) and none carries 0x0043, as from a
 *  PM5 whose firmware predates March 2026. Two, because 0x0043 arrives just after 0x003D. A curve
 *  fetched by command comes after both, so one is enough when neither has come. */
export function channelFor(strokes: Iterable<StrokeCurves>): CurveChannel {
  let older = 0,
    cmd = 0;
  for (const s of strokes) {
    if (trim(s.force_curve_v2)) return "force_curve_v2";
    if (trim(s.force_curve)) older++;
    if (trim(s.force_curve_cmd)) cmd++;
  }
  return older >= 2 ? "force_curve" : cmd && !older ? "force_curve_cmd" : "force_curve_v2";
}

/** What to show where `key`'s curve would be, or null when a stroke has one. */
export function noCurveText(strokes: Iterable<StrokeCurves>, key: CurveChannel): string | null {
  let n = 0,
    any = false;
  for (const s of strokes) {
    if (trim(s[key])) return null;
    n++;
    if (firstCurve(s)) any = true;
  }
  if (!n) return "waiting for the first stroke…";
  if (any) return "no curves on this channel: choose another channel";
  return n >= NO_CURVES_AFTER ? "this PM5 isn't sending force curves" : "waiting for the first force curve…";
}

/** Linear resampling to n points. */
export function resample(p: number[], n = 101): number[] {
  const m = p.length;
  return Array.from({ length: n }, (_, i) => {
    const x = (i * (m - 1)) / (n - 1),
      j = Math.floor(x),
      f = x - j;
    return j + 1 < m ? p[j] * (1 - f) + p[j + 1] * f : p[m - 1];
  });
}

export interface CurveMetrics {
  /** The resampled curve divided by its peak. */
  norm: number[];
  /** Peak force, in the curve's units. */
  fmax: number;
  /** Where the peak falls, in per cent of the drive (0-100). */
  a100: number;
  /** Where force first reaches 70% of peak, in per cent of the drive. */
  a70: number;
  /** How long force stays at 70% of peak or more after the peak, in per cent of the drive. */
  d70: number;
  /** Mean force as a per cent of peak (how full the curve is). */
  ram: number;
  /** Dips ("blips") on the way up: after force passes 50% of peak, it falls >=8% of peak then
   *  recovers >=5%. */
  dips: number;
  /** R² of a least-squares parabola fit (1 = a perfect parabola), RP3's stroke-quality score. */
  r2: number;
}

export function metrics(points: number[] | null | undefined): CurveMetrics | null {
  const tp = trim(points);
  if (!tp) return null;
  const r = resample(tp);
  const fmax = Math.max(...r),
    imax = r.indexOf(fmax);
  const mean = r.reduce((a, b) => a + b, 0) / r.length;
  const a70 = r.findIndex((v) => v >= 0.7 * fmax);
  let j = imax;
  while (j < 100 && r[j + 1] >= 0.7 * fmax) j++;
  let dips = 0,
    runMax = 0,
    inDip = false,
    lowest = 0;
  for (let i = 0; i < r.length; i++) {
    const v = r[i];
    if (v > runMax) {
      if (inDip && v - lowest >= 0.05 * fmax) {
        dips++;
        inDip = false;
      }
      runMax = v;
    }
    if (runMax >= 0.5 * fmax && runMax - v >= 0.08 * fmax && i < imax + 1) {
      if (!inDip) {
        inDip = true;
        lowest = v;
      }
      lowest = Math.min(lowest, v);
    }
  }
  return { norm: r.map((v) => v / fmax), fmax, a100: imax, a70, d70: j - imax, ram: (100 * mean) / fmax, dips, r2: parabolaR2(r) };
}

/** Least-squares y = a x² + b x + c on x in [0, 1]; returns R² (1 = a perfect parabola). */
export function parabolaR2(r: number[]): number {
  const n = r.length;
  let sx = 0,
    sx2 = 0,
    sx3 = 0,
    sx4 = 0,
    sy = 0,
    sxy = 0,
    sx2y = 0;
  for (let i = 0; i < n; i++) {
    const x = i / (n - 1),
      y = r[i];
    sx += x;
    sx2 += x * x;
    sx3 += x ** 3;
    sx4 += x ** 4;
    sy += y;
    sxy += x * y;
    sx2y += x * x * y;
  }
  const det = (m: number[][]) =>
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
    m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
    m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const A = [
      [sx4, sx3, sx2],
      [sx3, sx2, sx],
      [sx2, sx, n],
    ],
    B = [sx2y, sxy, sy],
    D = det(A);
  if (!D) return 0;
  const col = (k: number) => det(A.map((row, i) => row.map((v, jj) => (jj === k ? B[i] : v)))) / D;
  const [a, b, c] = [col(0), col(1), col(2)];
  const mean = sy / n;
  let ssr = 0,
    sst = 0;
  for (let i = 0; i < n; i++) {
    const x = i / (n - 1),
      f = a * x * x + b * x + c;
    ssr += (r[i] - f) ** 2;
    sst += (r[i] - mean) ** 2;
  }
  return sst ? Math.max(0, 1 - ssr / sst) : 0;
}

/** Savitzky-Golay smoothing, quadratic, over 5 points (about 15 cm of handle travel on the distance
 *  channel). It fits a parabola through each point and its neighbours, so the hump passes through
 *  and point-to-point ripple is averaged out. Upstream found a 7-point window lost a fifth of real
 *  dips, so it isn't offered. It does not steady the peak position: on a flat top the highest
 *  point wanders whatever the smoothing. The ends are reflected about the end point, so the rise
 *  and fall keep their slope. */
const SG5 = [-3, 12, 17, 12, -3].map((c) => c / 35);
export function savgol(p: number[]): number[];
export function savgol(p: number[] | null | undefined): number[] | null | undefined;
export function savgol(p: number[] | null | undefined): number[] | null | undefined {
  if (!p || p.length < 5) return p;
  const n = p.length,
    at = (i: number) => (i < 0 ? 2 * p[0] - p[-i] : i >= n ? 2 * p[n - 1] - p[2 * (n - 1) - i] : p[i]);
  return p.map((_, i) => {
    let v = 0;
    for (let k = -2; k <= 2; k++) v += SG5[k + 2] * at(i + k);
    return Math.max(0, v);
  });
}

/** The curve to analyse: the raw points, or those smoothed after trimming the zeros at each end. */
export function smoothed<T extends number[] | null | undefined>(raw: T, on: boolean): T | number[] {
  if (!on || !raw) return raw;
  const t = trim(raw);
  return t ? savgol(t) : raw;
}

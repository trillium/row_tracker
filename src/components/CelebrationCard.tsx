import type { PreviewNumbers } from "../lib/preview";

// The home page's link preview, drawn as the end card of the year-goal takeover
// that pm5-ha-bridge's strokes.html plays at the end of a row: a ring with one
// tick per row of the year's goal, lit for each row so far; the trophy rises
// into it once the goal is reached. Colours and shapes are strokes.html's.
//
// Rendered by next/og (satori): inline styles only, display flex on every
// element with more than one child. Child parts are called as functions, never
// as <Components/>, so the tree holds only host elements and the preview test
// can hand it to next/og's renderer in another process.

export const CARD = { width: 1200, height: 630 };

const FG = "#f2f5f8";
const DIM = "#8b97a5";
const LIVE = "#3fdc68";
const AHEAD = "#58a6ff";
const BEHIND = "#ffb020";
export const TICK_ON = "#ffd33d";
export const TICK_OFF = "#3b3320";
const CONFETTI = ["#3fdc68", "#2ea043", "#f2f5f8", "#ffd33d", "#58a6ff", "#ff7b72", "#d2a8ff"];
const GOLD_TEXT = "linear-gradient(180deg, #fffbe6 0%, #ffe27a 35%, #ffb800 62%, #fff0b0 100%)";

// The ring's SVG works in strokes.html's own units: viewBox -200..200, ticks
// from r 158 to 174, the first at twelve o'clock, going clockwise.
export const STAGE = { left: 64, size: 480 };
export const TICK_R = { inner: 158, outer: 174 };
export const tickAngle = (i: number, goal: number) => (i / goal) * 2 * Math.PI - Math.PI / 2;

const fmt = (v: number) => v.toLocaleString("en-US");

// The random pm5-ha-bridge's share clip seeds (tools/render_goal_clip.py),
// so every build scatters the same confetti.
function mulberry32(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// A preview is often shown a third of this size, so no piece lands on the
// words or inside the ring, where it would read as a stray mark.
function clearOfConfetti(x: number, y: number) {
  const ringX = STAGE.left + STAGE.size / 2;
  const ringY = CARD.height / 2;
  const inRing = Math.hypot(x - ringX, y - ringY) < (STAGE.size / 400) * (TICK_R.outer + 6);
  const onWords = x > 590 && x < 1140 && y > 100 && y < 530;
  return !inRing && !onWords;
}

function confetti() {
  const rand = mulberry32(7);
  const pieces = [];
  while (pieces.length < 56) {
    const x = rand() * CARD.width;
    const y = rand() * CARD.height;
    const w = 8 + rand() * 9;
    const h = w * (0.2 + rand() * 0.3);
    const turn = Math.round(rand() * 180);
    if (!clearOfConfetti(x, y)) continue;
    pieces.push(
      <div
        key={pieces.length}
        style={{
          position: "absolute",
          left: x,
          top: y,
          width: w,
          height: h,
          background: CONFETTI[pieces.length % CONFETTI.length],
          transform: `rotate(${turn}deg)`,
          opacity: 0.85,
        }}
      />,
    );
  }
  return pieces;
}

const p = (r: number, a: number) => `${(r * Math.cos(a)).toFixed(1)} ${(r * Math.sin(a)).toFixed(1)}`;

const SPARKLES: [number, number, number][] = [
  [-118, -70, 1], [122, -92, 0.8], [-136, 30, 0.7], [128, 40, 1.1], [-84, -128, 0.6], [92, 118, 0.75], [-104, 112, 0.9],
];

const CUP = "M-70-96h140a6 6 0 0 1 0 14h-8v42c0 46-30 72-62 76h0c-32-4-62-30-62-76v-42h-8a6 6 0 0 1 0-14z";

function trophy() {
  return (
    <g>
      <path
        d="M-62-68c-46 0-46 62 10 70M62-68c46 0 46 62-10 70"
        fill="none"
        stroke="url(#ggold)"
        strokeWidth="10"
        strokeLinecap="round"
      />
      <g fill="url(#ggold)">
        <path d={CUP} />
        <path d="M-12 34h24l6 28h-36z" />
        <rect x="-48" y="62" width="96" height="14" rx="4" />
        <rect x="-62" y="76" width="124" height="22" rx="5" />
      </g>
      <path
        d="M0-58l6.2 12.6 13.9 2-10 9.8 2.4 13.8L0-26.3-12.5-19.8l2.4-13.8-10-9.8 13.9-2z"
        fill="#fff6c8"
        opacity="0.92"
      />
    </g>
  );
}

function ring(n: PreviewNumbers, complete: boolean) {
  const ticks = Array.from({ length: n.goal }, (_, i) => {
    const a = tickAngle(i, n.goal);
    const c = Math.cos(a);
    const s = Math.sin(a);
    return (
      <line
        key={i}
        x1={(TICK_R.inner * c).toFixed(1)}
        y1={(TICK_R.inner * s).toFixed(1)}
        x2={(TICK_R.outer * c).toFixed(1)}
        y2={(TICK_R.outer * s).toFixed(1)}
        stroke={i < n.rows ? TICK_ON : TICK_OFF}
        strokeWidth="2.2"
        strokeLinecap="round"
      />
    );
  });
  const rays = Array.from({ length: 12 }, (_, i) => {
    const a = (i / 12) * 2 * Math.PI;
    return <path key={i} d={`M0 0L${p(200, a - 0.11)}L${p(200, a + 0.11)}Z`} fill={TICK_ON} opacity="0.13" />;
  });
  const sparkles = SPARKLES.map(([x, y, s], i) => (
    <path key={i} transform={`translate(${x} ${y}) scale(${s})`} d="M0-12L3-3 12 0 3 3 0 12-3 3-12 0-3-3Z" fill="#fff6c8" />
  ));
  return (
    <svg width={STAGE.size} height={STAGE.size} viewBox="-200 -200 400 400">
      <defs>
        <linearGradient id="ggold" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#fff6c8" />
          <stop offset="0.35" stopColor="#ffd33d" />
          <stop offset="0.72" stopColor="#d99400" />
          <stop offset="1" stopColor="#8a5600" />
        </linearGradient>
        <radialGradient id="gglow">
          <stop offset="0" stopColor="#ffd33d" stopOpacity="0.5" />
          <stop offset="1" stopColor="#ffd33d" stopOpacity="0" />
        </radialGradient>
      </defs>
      <circle r="150" fill="url(#gglow)" />
      {complete ? <g>{rays}</g> : null}
      <g>{ticks}</g>
      {complete ? trophy() : null}
      {complete ? <g>{sparkles}</g> : null}
    </svg>
  );
}

// What sits inside the ring: the trophy's year plate once the goal is reached
// (SVG text would need fonts the renderer does not give nested SVG), else the
// year itself above its goal.
function ringCentre(n: PreviewNumbers, complete: boolean) {
  const u = STAGE.size / 400;
  if (complete) {
    return (
      <div
        style={{
          position: "absolute",
          left: 0,
          top: STAGE.size / 2 + 87 * u - 12,
          width: STAGE.size,
          height: 24,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          fontSize: 15 * u,
          fontWeight: 800,
          letterSpacing: 2,
          color: "#4a3000",
        }}
      >
        {String(n.year)}
      </div>
    );
  }
  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        top: 0,
        width: STAGE.size,
        height: STAGE.size,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
      }}
    >
      <div
        style={{
          fontSize: 112,
          fontWeight: 800,
          lineHeight: 1,
          color: "#ffe27a",
          textShadow: "0 0 28px rgba(255,211,61,0.85)",
        }}
      >
        {String(n.year)}
      </div>
      <div style={{ marginTop: 14, fontSize: 20, color: DIM, letterSpacing: 1 }}>
        {`${fmt(n.goal)}-ROW GOAL`}
      </div>
    </div>
  );
}

function subLine(n: PreviewNumbers, complete: boolean): { text: string; color: string } {
  if (complete) return { text: `${n.year} goal complete`, color: LIVE };
  const k = Math.abs(n.pace);
  const rows = `${fmt(k)} ${k === 1 ? "row" : "rows"}`;
  if (n.pace > 0) return { text: `${rows} ahead of pace`, color: AHEAD };
  if (n.pace < 0) return { text: `${rows} behind pace`, color: BEHIND };
  return { text: "on pace", color: LIVE };
}

function stat(label: string, value: number) {
  return (
    <div key={label} style={{ display: "flex", flexDirection: "column", alignItems: "center", margin: "0 22px" }}>
      <div style={{ fontSize: 54, fontWeight: 800, lineHeight: 1.1, color: "#ffe27a" }}>{fmt(value)}</div>
      <div style={{ fontSize: 18, color: DIM, letterSpacing: 1 }}>{label.toUpperCase()}</div>
    </div>
  );
}

export function celebrationCard(n: PreviewNumbers) {
  const complete = n.rows >= n.goal;
  const sub = subLine(n, complete);
  const filled = Math.min(1, n.rows / n.goal);
  return (
    <div
      style={{
        position: "relative",
        display: "flex",
        alignItems: "center",
        width: CARD.width,
        height: CARD.height,
        fontFamily: "Inter",
        color: FG,
        backgroundColor: "#060504",
        backgroundImage: "radial-gradient(circle at 25% 50%, #3d2c06 0%, #140e03 40%, #060504 72%)",
      }}
    >
      <div style={{ position: "absolute", left: 0, top: 0, width: CARD.width, height: CARD.height, display: "flex" }}>
        {confetti()}
      </div>
      <div
        style={{
          position: "relative",
          display: "flex",
          marginLeft: STAGE.left,
          width: STAGE.size,
          height: STAGE.size,
        }}
      >
        {ring(n, complete)}
        {ringCentre(n, complete)}
      </div>
      <div
        style={{
          position: "relative",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          flex: 1,
          paddingRight: 24,
        }}
      >
        <div
          style={{
            fontSize: 96,
            fontWeight: 900,
            lineHeight: 1.05,
            letterSpacing: 2,
            color: "transparent",
            backgroundImage: GOLD_TEXT,
            backgroundClip: "text",
          }}
        >
          {`${fmt(n.rows)} rows`}
        </div>
        <div style={{ marginTop: 6, fontSize: 32, fontWeight: 700, letterSpacing: 2, color: sub.color }}>
          {sub.text.toUpperCase()}
        </div>
        <div style={{ display: "flex", marginTop: 24 }}>
          {stat("km rowed", n.km)}
          {stat("days rowed", n.daysRowed)}
          {stat("day streak", n.dayStreak)}
        </div>
        <div style={{ display: "flex", marginTop: 16 }}>
          {stat("most in a day", n.mostInADay)}
          {stat("best row streak", n.bestRowStreak)}
        </div>
        <div
          style={{
            display: "flex",
            marginTop: 28,
            width: 440,
            height: 8,
            borderRadius: 999,
            background: "#2a2410",
          }}
        >
          <div
            style={{
              display: "flex",
              width: `${filled * 100}%`,
              height: 8,
              borderRadius: 999,
              backgroundImage: "linear-gradient(90deg, #ffb800, #ffe27a)",
            }}
          />
        </div>
      </div>
    </div>
  );
}

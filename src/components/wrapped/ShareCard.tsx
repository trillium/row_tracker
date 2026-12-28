import type { WrappedStats } from "../../lib/wrapped/stats";
import { AMBER, EMPTY, GROUND, MUTED, SITE, TEAL, tealLevel } from "./theme";

// Rendered by next/og (satori): inline styles only, display flex on every
// element with more than one child, no Tailwind classes, default font.
export type CardVariant = "story" | "wide";

function Tile({ label, value, sub, big }: { label: string; value: string; sub?: string; big: number }) {
  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        flex: 1,
        background: "#111827",
        border: `2px solid ${TEAL[800]}`,
        borderRadius: big / 4,
        padding: big / 3,
      }}
    >
      <div style={{ display: "flex", fontSize: big / 2.6, color: MUTED }}>{label}</div>
      <div style={{ display: "flex", fontSize: big, fontWeight: 800, color: "white", marginTop: big / 8 }}>{value}</div>
      <div style={{ display: "flex", fontSize: big / 2.6, color: AMBER, minHeight: big / 2.6 }}>{sub ?? ""}</div>
    </div>
  );
}

export default function ShareCard({ stats, variant }: { stats: WrappedStats; variant: CardVariant }) {
  const story = variant === "story";
  const u = story ? 1 : 0.5;
  const pct = Math.min(100, Math.round((stats.rows / stats.goal) * 100));
  const sq = story ? 14 : 8;
  const gap = story ? 4 : 2;
  const squares = stats.daily.map((c, i) => (
    <div
      key={i}
      style={{
        display: "flex",
        width: sq,
        height: sq,
        marginRight: gap,
        marginBottom: gap,
        background: i < stats.paceSeries.length ? tealLevel(c) : EMPTY,
        borderRadius: 2,
      }}
    />
  ));
  const longest = stats.longestStreak?.days ?? 0;

  const header = (
    <div style={{ display: "flex", flexDirection: "column" }}>
      <div style={{ display: "flex", fontSize: 44 * u + (story ? 0 : 6), color: TEAL[300], fontWeight: 700 }}>Rowing Wrapped</div>
      <div style={{ display: "flex", fontSize: 150 * u, fontWeight: 800, color: "white", lineHeight: 1 }}>{String(stats.year)}</div>
    </div>
  );
  const rowsBlock = (
    <div style={{ display: "flex", flexDirection: "column" }}>
      <div style={{ display: "flex", fontSize: 420 * u, fontWeight: 800, color: AMBER, lineHeight: 1 }}>{String(stats.rows)}</div>
      <div style={{ display: "flex", fontSize: 56 * u, color: MUTED, marginTop: 8 * u }}>{`rows, of ${stats.goal}`}</div>
      <div style={{ display: "flex", width: "100%", height: 20 * u, background: EMPTY, borderRadius: 10 * u, marginTop: 20 * u }}>
        <div style={{ display: "flex", width: `${pct}%`, height: "100%", background: TEAL[400], borderRadius: 10 * u }} />
      </div>
    </div>
  );
  const tiles = (
    <div style={{ display: "flex", flexDirection: "column", width: "100%" }}>
      <div style={{ display: "flex", marginBottom: 24 * u }}>
        <Tile big={84 * u} label="Days rowed" value={String(stats.daysRowed)} />
        <div style={{ display: "flex", width: 24 * u }} />
        <Tile big={84 * u} label="Longest streak" value={`${longest} days`} />
      </div>
      <div style={{ display: "flex" }}>
        <Tile big={84 * u} label="Best month" value={stats.bestMonth.name.slice(0, 3)} sub={`${stats.bestMonth.rows} rows`} />
        <div style={{ display: "flex", width: 24 * u }} />
        <Tile big={84 * u} label="Biggest day" value={`${stats.biggestDay.rows} rows`} />
      </div>
    </div>
  );
  const grid = <div style={{ display: "flex", flexWrap: "wrap", width: "100%" }}>{squares}</div>;
  const url = (
    <div style={{ display: "flex", fontSize: story ? 36 : 22, color: MUTED }}>{`${SITE}/wrapped/${stats.year}`}</div>
  );

  if (story) {
    return (
      <div style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", width: 1080, height: 1920, background: GROUND, padding: 80 }}>
        {header}
        {rowsBlock}
        {tiles}
        {grid}
        {url}
      </div>
    );
  }
  return (
    <div style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", width: 1200, height: 630, background: GROUND, padding: 48 }}>
      <div style={{ display: "flex", justifyContent: "space-between", width: "100%" }}>
        <div style={{ display: "flex", flexDirection: "column", width: 520 }}>
          {header}
          {rowsBlock}
        </div>
        <div style={{ display: "flex", width: 560, alignItems: "center" }}>{tiles}</div>
      </div>
      {grid}
      {url}
    </div>
  );
}

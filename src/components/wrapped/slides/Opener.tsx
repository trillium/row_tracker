"use client";
import { Big, Line, SlideBox, type SlideProps } from "../ui";
import { TEAL } from "../theme";

export default function Opener({ stats, onStart, started }: SlideProps & { onStart: () => void; started: boolean }) {
  return (
    <SlideBox>
      <Big size="year" color={TEAL[300]}>{stats.year}</Big>
      <Line>Your rowing year, wrapped.</Line>
      {!started && (
        <button
          type="button"
          onClick={onStart}
          style={{ marginTop: 32, padding: "12px 28px", borderRadius: 999, background: TEAL[400], color: "#0a0a0a", fontWeight: 700, fontSize: 18, border: 0, position: "relative", zIndex: 3 }}
        >
          Tap to start
        </button>
      )}
    </SlideBox>
  );
}

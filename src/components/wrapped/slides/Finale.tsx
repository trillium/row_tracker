"use client";
import { useEffect, useRef, useState } from "react";
import { AMBER, TEAL, cardUrl } from "../theme";
import type { SlideProps } from "../ui";

const BTN = { padding: "10px 16px", borderRadius: 999, border: `1px solid ${TEAL[400]}`, background: "rgba(10,10,10,0.7)", color: "white", fontSize: 15, fontWeight: 600 } as const;

export default function Finale({ stats, reduced, onReplay }: SlideProps & { onReplay: () => void }) {
  const year = stats.year;
  const name = `rowing-wrapped-${year}.png`;
  const blobRef = useRef<Blob | null>(null);
  const [msg, setMsg] = useState("");

  // Fetched as the slide mounts so the Share press still holds iOS's user activation.
  useEffect(() => {
    let live = true;
    fetch(cardUrl(year))
      .then((r) => r.blob())
      .then((b) => {
        if (live) blobRef.current = b;
      })
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [year]);

  const share = async () => {
    const url = `${window.location.origin}/wrapped/${year}`;
    try {
      const blob = blobRef.current;
      if (blob) {
        const file = new File([blob], name, { type: "image/png" });
        if (navigator.canShare?.({ files: [file] })) {
          await navigator.share({ files: [file], url });
          return;
        }
      }
      if (navigator.share) {
        await navigator.share({ url });
        return;
      }
      await navigator.clipboard.writeText(url);
      setMsg("Link copied");
    } catch (e) {
      if ((e as Error)?.name !== "AbortError") setMsg("Could not share");
    }
  };

  const save = () => {
    const a = document.createElement("a");
    a.href = blobRef.current ? URL.createObjectURL(blobRef.current) : cardUrl(year);
    a.download = name;
    a.click();
  };

  const confetti = !reduced && stats.rows >= stats.goal;
  return (
    <div style={{ position: "relative", zIndex: 2, height: "100%", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", padding: "72px 24px 24px" }}>
      {confetti && (
        <div aria-hidden style={{ position: "absolute", left: "50%", top: "45%", pointerEvents: "none" }}>
          {Array.from({ length: 40 }, (_, i) => {
            const a = (i / 40) * Math.PI * 2;
            const r = 120 + ((i * 37) % 130);
            return (
              <span
                key={i}
                style={{
                  position: "absolute",
                  width: 10,
                  height: 10,
                  background: i % 3 === 0 ? AMBER : TEAL[400],
                  ["--dx" as string]: `${Math.cos(a) * r}px`,
                  ["--dy" as string]: `${Math.sin(a) * r}px`,
                  animation: "wconf 1500ms ease-out both",
                }}
              />
            );
          })}
        </div>
      )}
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        src={cardUrl(year)}
        alt={`Your Rowing Wrapped ${year} card`}
        style={{ maxHeight: "68%", maxWidth: "100%", aspectRatio: "9 / 16", borderRadius: 16, boxShadow: "0 10px 40px rgba(0,0,0,0.6)", animation: reduced ? "none" : "wrise 900ms ease-out both" }}
      />
      <div style={{ display: "flex", gap: 8, marginTop: 16, flexWrap: "wrap", justifyContent: "center" }}>
        <button type="button" style={BTN} onClick={share}>Share</button>
        <button type="button" style={BTN} onClick={save}>Save image</button>
        <button type="button" style={BTN} onClick={onReplay}>Watch again</button>
      </div>
      <div role="status" style={{ height: 20, marginTop: 8, fontSize: 14, color: TEAL[300] }}>{msg}</div>
    </div>
  );
}

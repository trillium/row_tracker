# PM5 force curve helpers

Two small pieces for reading the Concept2 PM5's force curve over Bluetooth, adapted from
[pm5-force-logger](https://github.com/jonstraveladventures/pm5-force-logger) by Jonathan Shock
(MIT License, copy in `LICENSE-pm5-force-logger`). Ported from JavaScript to TypeScript; the
logic is unchanged. Upstream commit: `e570210` (2026-11-26).

- `forceCurve.ts`: `ForceCurve` joins the force curve back together. The PM5 splits each stroke's
  curve across several BLE notifications on characteristic `0x003D` (force against time) and,
  on firmware from March 2026, `0x0043` (force against handle travel). Byte 0 of each packet is
  `(total packets << 4) | points in this packet`, byte 1 is the sequence number, then 16-bit
  little-endian points. Keep one `ForceCurve` per characteristic and feed it every notification;
  `add()` returns the whole curve on the last packet.
- `curve.ts`: the maths on a finished curve. `trim` drops the zeros at each end, `resample`
  gives 101 points, `metrics` gives peak force, peak position (% of drive), where force reaches
  70% of peak, how long it stays there, fullness, dips and a parabola fit (R², RP3's stroke-quality
  score). `savgol` / `smoothed` apply a 5-point Savitzky-Golay filter that removes most false dips
  from PM5 noise. `channelFor`, `firstCurve` and `noCurveText` pick which channel to draw.

Characteristic UUIDs follow `ce06XXXX-43e5-11e4-916c-0800200c9a66`, with `XXXX` the short id
above (Concept2, "PM Bluetooth Smart Communication Interface Definition").

Nothing in the app imports these yet. Tests: `src/__tests__/pm5Curve.test.ts`.

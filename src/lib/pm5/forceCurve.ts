// Adapted from pm5-force-logger (web/decode.js, class ForceCurve) by Jonathan Shock,
// https://github.com/jonstraveladventures/pm5-force-logger, MIT License.
// See ./LICENSE-pm5-force-logger. Ported to TypeScript; the logic is unchanged.

const u16 = (b: Uint8Array, i: number): number => b[i] | (b[i + 1] << 8);

/**
 * Reassemble a force curve that the PM5 sends across several BLE notifications
 * (characteristic 0x003D, force against time, and 0x0043, force against handle travel,
 * use the same packet scheme):
 *   byte 0 = (total packets << 4) | number of 16-bit points in this packet
 *   byte 1 = sequence number
 *   then the points, little-endian.
 * Feed every notification to add(); it returns the whole curve once the last packet arrives,
 * and null otherwise. Keep one instance per characteristic.
 */
export class ForceCurve {
  private parts: number[][] = [];
  private expected: number | null = null;

  add(b: Uint8Array): number[] | null {
    if (b.length < 2) return null;
    const total = b[0] >> 4,
      words = b[0] & 0x0f;
    if (b[1] === 0) {
      // a new curve always starts at sequence 0
      this.parts = [];
      this.expected = total;
    }
    if (this.expected === null) return null; // joined mid-curve; wait for the next one
    const pts: number[] = [];
    for (let k = 0; k < words; k++) if (3 + 2 * k < b.length) pts.push(u16(b, 2 + 2 * k));
    this.parts.push(pts);
    if (this.parts.length >= this.expected) {
      const curve = this.parts.flat();
      this.parts = [];
      this.expected = null;
      return curve;
    }
    return null;
  }
}

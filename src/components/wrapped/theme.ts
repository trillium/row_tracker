// Colours shared by the story and the share image. Teal levels follow the
// activity map's DayCell (teal 800 up to 300 as a day's rows grow).
export const GROUND = "#0a0a0a";
export const AMBER = "#fbbf24";
export const TEAL = { 300: "#5eead4", 400: "#2dd4bf", 500: "#14b8a6", 600: "#0d9488", 700: "#0f766e", 800: "#115e59" };
export const EMPTY = "#1e293b";
export const MUTED = "#94a3b8";

export function tealLevel(count: number): string {
  if (count <= 0) return EMPTY;
  if (count === 1) return TEAL[800];
  if (count === 2) return TEAL[700];
  if (count === 3) return TEAL[600];
  if (count <= 6) return TEAL[500];
  if (count <= 8) return TEAL[400];
  return TEAL[300];
}

export function cardUrl(year: number): string {
  return `/wrapped/${year}/card`;
}
export const SITE = "row-tracker.vercel.app";

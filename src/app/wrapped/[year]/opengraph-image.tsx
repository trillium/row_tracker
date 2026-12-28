import { ImageResponse } from "next/og";
import ShareCard from "../../../components/wrapped/ShareCard";
import { loadWrapped, rowingYears } from "../../../lib/wrapped/load";

export const size = { width: 1200, height: 630 };
export const contentType = "image/png";
export const alt = "Rowing Wrapped";

export async function generateStaticParams() {
  return (await rowingYears()).map((y) => ({ year: String(y) }));
}

export default async function Image({ params }: { params: Promise<{ year: string }> }) {
  const { year } = await params;
  return new ImageResponse(<ShareCard stats={await loadWrapped(Number(year))} variant="wide" />, size);
}

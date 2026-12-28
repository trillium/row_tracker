import { ImageResponse } from "next/og";
import ShareCard from "../../../../components/wrapped/ShareCard";
import { loadWrapped, rowingYears } from "../../../../lib/wrapped/load";

export const dynamic = "force-static";

export async function generateStaticParams() {
  return (await rowingYears()).map((y) => ({ year: String(y) }));
}

export async function GET(_req: Request, { params }: { params: Promise<{ year: string }> }) {
  const { year } = await params;
  return new ImageResponse(<ShareCard stats={await loadWrapped(Number(year))} variant="story" />, {
    width: 1080,
    height: 1920,
  });
}

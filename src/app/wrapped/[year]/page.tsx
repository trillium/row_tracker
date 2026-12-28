import type { Metadata } from "next";
import { notFound } from "next/navigation";
import WrappedStory from "../../../components/wrapped/WrappedStory";
import { loadWrapped, rowingYears } from "../../../lib/wrapped/load";

export const dynamicParams = false;

export async function generateStaticParams() {
  return (await rowingYears()).map((y) => ({ year: String(y) }));
}

export async function generateMetadata({ params }: { params: Promise<{ year: string }> }): Promise<Metadata> {
  const { year } = await params;
  const s = await loadWrapped(Number(year));
  const description = `${s.rows} rows, ${s.daysRowed} days on the erg, a longest streak of ${s.longestStreak?.days ?? 0} days.`;
  const image = `/wrapped/${year}/opengraph-image`;
  return {
    // Social image URLs must be absolute; the root layout sets no base.
    metadataBase: new URL("https://row-tracker.vercel.app"),
    title: `Rowing Wrapped ${year}`,
    description,
    robots: { index: false, follow: false },
    openGraph: { title: `Rowing Wrapped ${year}`, description, images: [image] },
    twitter: { card: "summary_large_image", title: `Rowing Wrapped ${year}`, description, images: [image] },
  };
}

export default async function WrappedPage({ params }: { params: Promise<{ year: string }> }) {
  const { year } = await params;
  const y = Number(year);
  if (!(await rowingYears()).includes(y)) notFound();
  return <WrappedStory stats={await loadWrapped(y)} />;
}

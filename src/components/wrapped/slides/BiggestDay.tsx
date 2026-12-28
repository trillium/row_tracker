"use client";
import { Big, Line, SlideBox, Small, fmtDate, type SlideProps } from "../ui";
import { AMBER } from "../theme";

export default function BiggestDay({ stats }: SlideProps) {
  const { rows, dates } = stats.biggestDay;
  const latest = dates[dates.length - 1];
  const more = dates.length - 1;
  return (
    <SlideBox>
      <Big color={AMBER}>{rows}</Big>
      <Line>{`rows in one day, on ${fmtDate(latest)}${more > 0 ? ` and ${more} more day${more > 1 ? "s" : ""} like it` : ""}`}</Line>
      <Small>{`${stats.doubleDays} days you rowed more than once.`}</Small>
    </SlideBox>
  );
}

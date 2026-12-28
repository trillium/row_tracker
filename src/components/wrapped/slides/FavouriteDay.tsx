"use client";
import { Bars, Line, SlideBox, type SlideProps } from "../ui";

export default function FavouriteDay({ stats, reduced }: SlideProps) {
  const f = stats.favouriteWeekday;
  return (
    <SlideBox>
      <Line>{`${f.name}s were your day: ${f.rows} rows.`}</Line>
      <Bars values={stats.byWeekday} labels={["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]} reduced={reduced} />
    </SlideBox>
  );
}

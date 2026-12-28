"use client";
import { Bars, Big, Line, SlideBox, type SlideProps } from "../ui";
import { AMBER } from "../theme";

export default function BestMonth({ stats, reduced }: SlideProps) {
  return (
    <SlideBox>
      <Big size="word" color={AMBER}>{stats.bestMonth.name}</Big>
      <Line>{`${stats.bestMonth.rows} rows, your biggest month.`}</Line>
      <Bars values={stats.byMonth} labels={["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]} reduced={reduced} />
    </SlideBox>
  );
}

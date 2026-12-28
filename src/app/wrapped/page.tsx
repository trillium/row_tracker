import { redirect } from "next/navigation";
import { rowingYears } from "../../lib/wrapped/load";

export default async function WrappedIndex() {
  const years = await rowingYears();
  redirect(`/wrapped/${years[years.length - 1]}`);
}

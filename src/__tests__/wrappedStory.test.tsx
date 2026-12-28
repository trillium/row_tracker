// Intent: the yearly rowing recap's story: it moves on a press, honours
// reduced motion, and hands the finished card to the phone's share sheet.
import "@testing-library/jest-dom";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { readFileSync } from "fs";
import { join } from "path";
import WrappedStory from "../components/wrapped/WrappedStory";
import { wrappedStats } from "../lib/wrapped/stats";

const lines = readFileSync(
  join(process.cwd(), "src/__tests__/fixtures/rows-2026-12-27.txt"),
  "utf-8"
)
  .split("\n")
  .filter((l) => l.trim());
const stats = wrappedStats(lines, 2026, "2026-12-27");

function mockReducedMotion(reduce: boolean) {
  window.matchMedia = ((query: string) => ({
    matches: reduce && query.includes("prefers-reduced-motion"),
    media: query,
    addEventListener: () => {},
    removeEventListener: () => {},
  })) as unknown as typeof window.matchMedia;
}

afterEach(() => {
  jest.restoreAllMocks();
});

test("Next moves from the opener to the rows slide", () => {
  mockReducedMotion(false);
  render(<WrappedStory stats={stats} />);
  expect(screen.getByText("Your rowing year, wrapped.")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Next" }));
  expect(screen.queryByText("Your rowing year, wrapped.")).not.toBeInTheDocument();
  expect(screen.getByText(/^rows/)).toBeInTheDocument();
});

test("reduced motion shows the final rows number at once", async () => {
  mockReducedMotion(true);
  render(<WrappedStory stats={stats} />);
  await act(async () => {});
  fireEvent.click(screen.getByRole("button", { name: "Next" }));
  expect(screen.getByText("361")).toBeInTheDocument();
});

test("Share hands the card to the share sheet as rowing-wrapped-2026.png", async () => {
  mockReducedMotion(true);
  const png = new Blob([new Uint8Array([137, 80, 78, 71])], { type: "image/png" });
  global.fetch = jest.fn().mockResolvedValue({ blob: () => Promise.resolve(png) }) as unknown as typeof fetch;
  const share = jest.fn().mockResolvedValue(undefined);
  Object.assign(navigator, { share, canShare: () => true });

  render(<WrappedStory stats={stats} />);
  await act(async () => {});
  // The finale is the last slide: press Next to it.
  const next = screen.getByRole("button", { name: "Next" });
  for (let i = 0; i < 20 && !screen.queryByRole("button", { name: "Share" }); i++) fireEvent.click(next);
  await waitFor(() => expect(global.fetch).toHaveBeenCalledWith("/wrapped/2026/card"));
  await act(async () => {});
  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: "Share" }));
  });
  expect(share).toHaveBeenCalledTimes(1);
  const arg = share.mock.calls[0][0];
  expect(arg.files).toHaveLength(1);
  expect(arg.files[0].name).toBe("rowing-wrapped-2026.png");
  expect(arg.files[0].type).toBe("image/png");
});

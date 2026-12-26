// The three featured findings. HiDF group rates live in results.md. Speech scores
// and source-overlap flags come from the same runs as the comparison grid.
import type { buildResults } from "./guide";
import { runs } from "./status";

export const stories = [
  { id: "false-alarms", label: "False alarms", title: "Similar rankings, different false alarms" },
  { id: "speech-transfer", label: "Speech transfer", title: "AASIST struggled on new speech" },
  { id: "pretraining", label: "Pretraining", title: "The multilingual model scored higher on three speech tests" },
];

type Results = ReturnType<typeof buildResults>;

export function hiDF(video: Results["video"]) {
  const { head, rows } = video.race;
  const groups = rows.map((row) => ({
    name: row[0].text,
    real: parseInt(row[1].text.replaceAll(",", ""), 10),
    rates: ["GenD", "SBI", "Xception"].map((model) => parseFloat(row[head.indexOf(model + " FPR")].text)),
  })).sort((a, b) => b.rates[0] - a.rates[0]);
  // Show exact counts from the table, never reconstruct them from rounded rates.
  const row = rows.find((r) => r[0].text === "Indian");
  const count = row?.[head.indexOf("GenD FPR")].text.match(/\((\d+)\/(\d+)\)/);
  const flagged = Number(count?.[1]);
  const indian = groups.find((g) => g.name === "Indian");
  if (!indian || indian.real !== Number(count?.[2]) || Math.round(100 * flagged / indian.real) !== indian.rates[0])
    throw new Error("Check the HiDF false alarm count (flagged/real) against the group table in results.md");
  return { groups, indian, flagged };
}

export function speechScore(model: string, set: string, label: string) {
  const run = runs.get(model + "|" + set);
  if (!run) throw new Error("Missing featured run: " + model + " on " + set);
  return { label, value: run.auc, overlap: run.flags.includes("source overlap") };
}

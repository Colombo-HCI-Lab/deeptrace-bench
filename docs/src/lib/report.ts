// The three featured findings. HiDF group rates live in results.md. Speech scores
// and source-overlap flags come from the same runs as the comparison grid.
import type { buildResults } from "./guide";
import { runs } from "./status";

export const stories = [
  { id: "false-alarms", title: "Similar rankings, different false alarms" },
  { id: "speech-transfer", title: "AASIST struggled on new speech" },
  { id: "pretraining", title: "The multilingual model scored higher on three speech tests" },
];

type Results = ReturnType<typeof buildResults>;

export function hiDF({ head, rows }: Results["race"]) {
  const groups = rows.map((row) => ({
    name: row[0],
    real: parseInt(row[1].replaceAll(",", ""), 10),
    rates: ["GenD", "SBI", "Xception"].map((model) => parseFloat(row[head.indexOf(model + " FPR")])),
  })).sort((a, b) => b.rates[0] - a.rates[0]);
  // Show exact counts from the table, never reconstruct them from rounded rates.
  const row = rows.find((r) => r[0] === "Indian");
  const count = row?.[head.indexOf("GenD FPR")].match(/\((\d+)\/(\d+)\)/);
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

// Project only reviewed aggregates. Never enumerate a local store or ship raw provenance.
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { parse } from "csv-parse/sync";
import { D } from "../lib/status";
import { GRID_NAMES, SPEECH, FACES } from "../lib/guide";

const read = (file: string) => readFileSync("../results/" + file, "utf8");
const csv = (path: string): Record<string, string>[] => parse(read(path), { columns: true, skip_empty_lines: true });
const number = (value: unknown) => (value == null || value === "" ? null : Number(value));
const language = new Intl.DisplayNames("en", { type: "language" });
const languageName = (code: string) => (code === "bn" ? "Bengali" : language.of(code)!);
const measures = (row: Record<string, unknown>) => ({
  real: Number(row.n_real),
  fake: Number(row.n_fake),
  failed: Number(row.n_failed),
  auc: number(row.auc),
  aucLo: number(row.auc_lo),
  aucHi: number(row.auc_hi),
  eer: number(row.eer),
  eerLo: number(row.eer_lo),
  eerHi: number(row.eer_hi),
  one: number(row.tpr_at_fpr01),
  five: number(row.tpr_at_fpr05),
});

function build() {
  const revision = process.env.GITHUB_SHA || execFileSync("git", ["rev-parse", "HEAD"], { encoding: "utf8" }).trim();
  const models = D.models
    .filter((m) => D.runs.some((r) => r.model === m.id))
    .map((m) => {
      const family = [...SPEECH, ...FACES].find((g) => g.models.includes(m.id));
      return {
        id: m.id,
        name: m.name,
        input: m.modality,
        family:
          m.modality === "audio"
            ? (["ASVspoof only", "Multilingual front end", "Multilingual training"][SPEECH.indexOf(family!)] ?? "Other")
            : (family?.label ?? "Other"),
      };
    });
  const sets = D.evalsets
    .filter((e) => D.runs.some((r) => r.evalset === e.id))
    .map((e) => {
      const quick = e.id.endsWith("_quick");
      const [name, sub] = GRID_NAMES[e.id.replace(/_quick$/, "")] ?? [e.id, ""];
      const datasets = D.datasets.filter((d) => d.evalsets.includes(e.id));
      const declared = datasets.flatMap((d) => d.languages).map(languageName);
      const langs =
        datasets.length === 1 && datasets[0].languages.length === 1
          ? [languageName(datasets[0].languages[0])]
          : declared.includes(sub)
            ? [sub]
            : [];
      const probe = e.probe;
      const warnings = [
        ...(quick ? ["quick subset"] : []),
        ...(probe
          ? [
              `shortcut check, ${probe.audible == null ? "incl. sample rate" : "audible"} AUC ${(probe.audible ?? probe.all).toFixed(3)}`,
            ]
          : []),
      ];
      return {
        id: e.id,
        name: name + (quick ? " · quick" : ""),
        langs,
        modality: e.modality,
        warnings,
        datasets: datasets.map((d) => d.name),
      };
    });
  const runs = D.runs.flatMap((r) => {
    const dir = r.run_id + "/";
    if (!existsSync("../results/" + dir + "summary.json")) return [];
    const s = JSON.parse(read(dir + "summary.json"));
    if (s.run_id !== r.run_id || s.model !== r.model || s.evalset !== r.evalset) throw Error("Run mismatch " + dir);
    const provenance = existsSync("../results/" + dir + "provenance.json") ? JSON.parse(read(dir + "provenance.json")) : null;
    const hashes = provenance?.config_hashes;
    const group = (key: string) => (existsSync("../results/" + dir + "by_" + key + ".csv") ? csv(dir + "by_" + key + ".csv") : []);
    const languages = group("language")
      .filter((g) => g.group !== "<null>")
      .map((g) => ({
        name: languageName(g.group),
        ...measures(g),
      }));
    const methods = group("method")
      .filter((g) => g.group !== "<null>" && +g.n_fake > 0)
      .map((g) => ({
        name: g.group,
        fake: +g.n_fake,
        real: +g.n_real,
        failed: +g.n_failed,
        detection: g.fnr === "" ? null : 1 - Number(g.fnr),
        cutoff: number(g.threshold),
      }));
    const c = s.compute?.measured ? s.compute : null;
    const hardware = c?.env?.gpu && c.env.cpu ? [c.env.gpu, c.env.cpu, c.env.torch, c.env.cuda_runtime].join(" / ") : null;
    const overall = measures(s.overall);
    // Unknown configurations are inspection-only. Separate differing evaluation and sample definitions.
    const config = hashes?.eval && hashes.evalset ? [hashes.eval, hashes.evalset, overall.real, overall.fake].join("/") : r.run_id;
    return [
      {
        id: r.run_id,
        model: r.model,
        target: r.evalset,
        config,
        languages,
        methods,
        overall,
        flags: r.flags,
        reasons: r.reasons,
        failures: Object.entries(s.failures ?? {}).map(([k, v]) => k + " " + v),
        hardware: hardware as string | null,
        ms: number(c?.infer_ms?.p50),
        gb: number(c?.cuda_max_allocated_gb),
        speed: number(c?.items_per_s),
        energy: number(c?.energy_wh_per_1k_items),
        seconds: number(c?.wall_s),
      },
    ];
  });
  const index = new Map(runs.map((r) => [r.id, r]));
  const partitions = new Map(csv("audio_partitions.csv").map((p) => [p.evalset, p]));
  const refs = new Map(
    csv("audio_runs.csv").map((r) => {
      const run = index.get(r.published);
      if (run?.target !== r.evalset || run.model !== r.model) throw Error("Missing transfer reference " + r.published);
      return [r.model + "/" + r.evalset, { published: r.published, archive: r.archive }];
    }),
  );
  const transfers = csv("audio_cutoff_transfer.csv").map((r) => {
    const ref = (id: string) => {
      const x = refs.get(r.model + "/" + id);
      if (!x) throw Error("Unknown source or target " + id);
      return x;
    };
    const fields = [
      "budget_pct",
      "cutoff",
      "cal_n",
      "cal_failed",
      "cal_fp",
      "cal_fpr",
      "real_n",
      "real_failed",
      "fake_n",
      "fake_failed",
      "fp",
      "tp",
      "fpr",
      "fpr_lo",
      "fpr_hi",
      "tpr",
      "tpr_lo",
      "tpr_hi",
    ] as const;
    const values = {} as Record<(typeof fields)[number], number>;
    for (const k of fields) {
      if (!r[k] || !Number.isFinite(+r[k])) throw Error("Invalid transfer value " + k);
      values[k] = +r[k];
    }
    const source = partitions.get(r.source)!;
    const target = partitions.get(r.target)!;
    if (
      values.cal_n + values.cal_failed !== +source.cal_total ||
      values.real_n + values.real_failed !== +target.real_total ||
      values.fake_n + values.fake_failed !== +target.fake_total ||
      Math.abs(values.fp / values.real_n - values.fpr) > 1e-10 ||
      Math.abs(values.tp / values.fake_n - values.tpr) > 1e-10 ||
      Math.abs(values.cal_fp / values.cal_n - values.cal_fpr) > 1e-10
    ) {
      throw Error("Inconsistent transfer counts for " + [r.model, r.source, r.target].join("/"));
    }
    return {
      ...values,
      calSpeakers: +source.cal_speakers,
      realSpeakers: +target.real_speakers,
      model: r.model,
      source: r.source,
      target: r.target,
      calibration: ref(r.source),
      evaluation: ref(r.target),
      sourceVerdict: r.source_verdict,
      targetVerdict: r.target_verdict,
    };
  });
  return { revision, models, sets, runs, transfers };
}

export type ExplorerData = ReturnType<typeof build>;
export function GET() {
  return Response.json(build());
}

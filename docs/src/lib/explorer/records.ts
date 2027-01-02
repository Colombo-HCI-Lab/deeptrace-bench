import type { ExplorerData } from "../../pages/explorer.json";

export type Run = ExplorerData["runs"][number];
export type Transfer = ExplorerData["transfers"][number];
export type Model = ExplorerData["models"][number];
type SetInfo = ExplorerData["sets"][number];
export const unique = <T>(items: T[]) => [...new Set(items)];
export const pct = (n: number | null) => (n == null ? "—" : n > 0 && n < 0.0001 ? "<0.01%" : (100 * n).toFixed(2) + "%");
export const interval = (lo: number | null, hi: number | null) =>
  lo == null || hi == null ? "CI unavailable" : pct(lo) + " – " + pct(hi);
export const fmt = (n: number | null) => (n == null ? "—" : n.toLocaleString("en-US", { maximumFractionDigits: 3 }));

export function project(data: ExplorerData) {
  const sets = new Map(data.sets.map((s) => [s.id, s]));
  const models = new Map(data.models.map((m) => [m.id, m]));
  const runs = new Map(data.runs.map((r) => [r.id, r]));

  function base(r: Run, s: SetInfo, m: Model) {
    return {
      detector: m.name,
      model: m.id,
      family: m.family,
      input: m.input,
      target: s.id,
      run: r.id,
      evaluation_config: r.config,
      hardware: r.hardware,
      median_inference_ms: r.ms,
      peak_allocated_gb: r.gb,
      items_s: r.speed,
      wh_per_1000: r.energy,
      wall_s: r.seconds,
      run_failures: r.failures.join(", "),
      warnings: [...r.flags, ...s.warnings].join(" · "),
      reasons: r.reasons.join(" · "),
    };
  }
  function pooled(r: Run, budget: number, language: string, method?: Run["methods"][number]) {
    const group = r.languages.find((l) => l.name === language);
    const g = group ?? r.overall;
    const a = base(r, sets.get(r.target)!, models.get(r.model)!);
    const counts = method ?? g;
    const small = Math.min(counts.real, counts.fake) < 30;
    const warnings = [
      a.warnings,
      counts.real === 0 && "no genuine controls",
      small && (counts.real > 0 || counts.fake < 30) && "small group",
    ]
      .filter(Boolean)
      .join(" · ");
    return {
      ...a,
      warnings,
      protocol: method ? "overall EER cutoff" : "per-set optimum",
      language: group?.name ?? "",
      generator: method?.name ?? "",
      budget_pct: method ? null : budget,
      cutoff: method?.cutoff ?? null,
      source: r.target,
      calibration_run: null,
      calibration_archive: null,
      evaluation_archive: null,
      cal_n: null,
      cal_failed: null,
      cal_fp: null,
      cal_fpr: null,
      real: counts.real,
      fake: counts.fake,
      failed: counts.failed,
      real_failed: null,
      fake_failed: null,
      fp: null,
      tp: null,
      fpr: null,
      fpr_lo: null,
      fpr_hi: null,
      tpr: method ? method.detection : budget === 1 ? g.one : g.five,
      tpr_lo: null,
      tpr_hi: null,
      auc: method ? null : g.auc,
      auc_lo: method ? null : g.aucLo,
      auc_hi: method ? null : g.aucHi,
      eer: method ? null : g.eer,
      eer_lo: method ? null : g.eerLo,
      eer_hi: method ? null : g.eerHi,
    };
  }
  function frozen(t: Transfer) {
    const r = runs.get(t.evaluation.published)!;
    const cal = runs.get(t.calibration.published)!;
    const a = base(r, sets.get(t.target)!, models.get(t.model)!);
    const sourceFlags = [...cal.flags, ...sets.get(t.source)!.warnings].map((f) => "calibration " + f);
    const warnings = unique(
      [
        ...r.flags,
        ...sets.get(t.target)!.warnings,
        ...sourceFlags,
        ...(t.sourceVerdict === "clean" ? [] : ["calibration " + t.sourceVerdict.replaceAll("_", " ")]),
        ...(t.targetVerdict === "clean" ? [] : [t.targetVerdict.replaceAll("_", " ")]),
        ...(t.calSpeakers && t.calSpeakers < 30 ? [t.calSpeakers + " calibration speakers"] : []),
        ...(t.realSpeakers && t.realSpeakers < 30 ? [t.realSpeakers + " genuine test speakers"] : []),
        ...(t.evaluation.archive !== r.id ? ["costs from a different pooled run"] : []),
        ...(Math.min(t.real_n, t.fake_n, t.cal_n) < 30 ? ["small group"] : []),
        ...(t.source.startsWith("sea_") || t.target.startsWith("sea_") ? ["speaker independence unknown"] : []),
      ].filter(Boolean),
    ).join(" · ");
    return {
      ...a,
      warnings,
      reasons: unique([a.reasons, ...cal.reasons].filter(Boolean)).join(" · "),
      protocol: "frozen",
      language: "",
      generator: "",
      budget_pct: t.budget_pct,
      cutoff: t.cutoff,
      source: t.source,
      calibration_run: cal.id,
      calibration_archive: t.calibration.archive,
      evaluation_archive: t.evaluation.archive,
      cal_n: t.cal_n,
      cal_failed: t.cal_failed,
      cal_fp: t.cal_fp,
      cal_fpr: t.cal_fpr,
      real: t.real_n + t.real_failed,
      fake: t.fake_n + t.fake_failed,
      failed: t.real_failed + t.fake_failed,
      real_failed: t.real_failed,
      fake_failed: t.fake_failed,
      fp: t.fp,
      tp: t.tp,
      fpr: t.fpr,
      fpr_lo: t.fpr_lo,
      fpr_hi: t.fpr_hi,
      tpr: t.tpr,
      tpr_lo: t.tpr_lo,
      tpr_hi: t.tpr_hi,
      auc: null,
      auc_lo: null,
      auc_hi: null,
      eer: null,
      eer_lo: null,
      eer_hi: null,
    };
  }
  return { sets, models, runs, pooled, frozen };
}
export type Row = ReturnType<ReturnType<typeof project>["pooled" | "frozen"]>;
export const exceeds = (r: Row) => r.fpr != null && r.fpr > r.budget_pct! / 100;
export function frontier(rows: Row[]) {
  // Descriptive only. Exclude unresolved directions and observed budget overruns.
  const eligible = rows.filter((r) => !exceeds(r) && !/unchecked|no parity|cross-corpus/.test(r.warnings));
  return eligible
    .filter(
      (r) =>
        !eligible.some(
          (s) =>
            s.median_inference_ms! <= r.median_inference_ms! &&
            s.tpr! >= r.tpr! &&
            (s.median_inference_ms! < r.median_inference_ms! || s.tpr! > r.tpr!),
        ),
    )
    .sort((a, b) => a.median_inference_ms! - b.median_inference_ms!);
}

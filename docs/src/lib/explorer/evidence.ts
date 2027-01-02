import { html } from "lit-html";
import { exceeds, fmt, frontier, interval, pct, type Row } from "./records";

export function evidence(rows: Row[], revision: string, compute = false) {
  const source = "https://github.com/Colombo-HCI-Lab/deeptrace-bench/blob/" + revision + "/results/";
  const frozen = rows[0].protocol === "frozen";
  const generator = !!rows[0].generator;
  const link = (run: string, path = "summary.json") => source + run + "/" + path;
  const front = compute ? frontier(rows) : [];
  return html`<div class="scroll" tabindex="0" role="region" aria-label="Comparison evidence">
    <table class="evidence">
      <thead>
        <tr>
          <th>${generator ? "Generator or method" : "Detector"}</th>
          <th>Fakes caught</th>
          ${
            frozen
              ? html`<th>False alarms</th>
                  <th>Calibration</th>`
              : generator
                ? ""
                : html`<th>AUC · 95% CI</th>
                    <th>EER · 95% CI</th>`
          }
          <th>Sample & failures</th>
          ${
            compute
              ? html`<th>Median ms</th>
                  <th>Peak GB</th>
                  <th>Clips/s</th>`
              : ""
          }
          <th>Evidence</th>
        </tr>
      </thead>
      <tbody>
        ${rows.map(
          (r, i) =>
            html`<tr id=${"row-" + i} tabindex="-1">
              <th scope="row">
                ${compute ? i + 1 + ". " : ""}${r.generator || r.detector}
                ${front.includes(r) ? html`<small class="within">On frontier</small>` : ""}
                <small class="warning">${r.warnings}</small>
              </th>
              <td>
                ${pct(r.tpr)}${
                  frozen
                    ? html`<small>${fmt(r.tp)} / ${fmt(r.fake - r.fake_failed!)}</small>
                        <small>${interval(r.tpr_lo, r.tpr_hi)}</small>`
                    : html`<small>CI unavailable</small>`
                }
              </td>
              ${
                frozen
                  ? html`<td class=${exceeds(r) ? "warning" : "within"}>
                        ${pct(r.fpr)} · ${exceeds(r) ? "over" : "within"} <small>${fmt(r.fp)} / ${fmt(r.real - r.real_failed!)}</small
                        ><small>${interval(r.fpr_lo, r.fpr_hi)}</small>
                      </td>
                      <td>
                        ${pct(r.cal_fpr)}<small>${fmt(r.cal_fp)} / ${fmt(r.cal_n)}</small><small>${fmt(r.cal_failed)} failed</small>
                      </td>`
                  : generator
                    ? ""
                    : html`<td>
                          ${fmt(r.auc)}<small
                            >${r.auc_lo == null || r.auc_hi == null ? "CI unavailable" : fmt(r.auc_lo) + " – " + fmt(r.auc_hi)}</small
                          >
                        </td>
                        <td>${pct(r.eer)}<small>${interval(r.eer_lo, r.eer_hi)}</small></td>`
              }
              <td>
                ${fmt(r.real)} real · ${fmt(r.fake)} fake<small
                  >${fmt(r.failed)} failed ${frozen ? `(${r.real_failed} real, ${r.fake_failed} fake)` : ""}</small
                >
              </td>
              ${
                compute
                  ? html`<td>${fmt(r.median_inference_ms)}</td>
                      <td>${fmt(r.peak_allocated_gb)}</td>
                      <td>${fmt(r.items_s)}</td>`
                  : ""
              }
              <td>
                <details>
                  <summary>Inspect</summary>
                  <p>Cutoff ${r.cutoff == null ? "unavailable" : String(r.cutoff)}</p>
                  <a href=${link(r.run)}>Published run</a>
                  ${
                    frozen
                      ? html` · <a href=${link(r.calibration_run!)}>Calibration run</a> ·
                          <a href=${source + "audio_cutoff_transfer.csv"}>Transfer CSV</a>
                          <p>
                            Archive IDs from the <a href=${source + "audio_runs.csv"}>run map</a> · ${r.calibration_archive} →
                            ${r.evaluation_archive}
                          </p>`
                      : ""
                  }
                  ${generator || r.language ? html` · <a href=${link(r.run, generator ? "by_method.csv" : "by_language.csv")}>Group CSV</a>` : ""}
                  <p>${r.reasons}</p>
                  <p>Full run · ${r.hardware ?? "hardware unavailable"}</p>
                  <p>
                    ${fmt(r.median_inference_ms)} ms median inference · ${fmt(r.peak_allocated_gb)} GB peak allocated ·
                    ${fmt(r.items_s)} clips/s · ${fmt(r.wh_per_1000)} Wh/1k clips · ${fmt(r.wall_s)} s total
                  </p>
                  <p>Full run failures · ${r.run_failures || "none reported"}</p>
                </details>
              </td>
            </tr>`,
        )}
      </tbody>
    </table>
  </div>`;
}

import { html, svg } from "lit-html";
import { exceeds, frontier, interval, pct, unique, type Row } from "./records";

const petrol = "#155a6b",
  sienna = "#a24219",
  ink = "#231c16";
const palette = [petrol, "#bb5826", "#7360a0", "#846f13", "#437c32", "#af3864", "#3150ad", "#904522", "#455661"];
const ticks = [0, 0.25, 0.5, 0.75, 1];
const label = (r: Row) => r.generator || r.detector;
export function rates(rows: Row[], frozen: boolean, budget: number) {
  const height = 54 + rows.length * 60;
  const width = frozen ? 278 : 610;
  function axis(x: number, key: "tpr" | "fpr", title: string) {
    const at = (v: number) => x + v * width;
    return svg`
      <text x=${x} y="16" font-weight="bold">${title}</text>
      ${ticks.map(
        (t) => svg`<path d="M${at(t)} 29V${height - 8}" stroke="#ded6cc"/>
        <text x=${at(t)} y="39" text-anchor="middle" font-size="11">${t * 100}%</text>`,
      )}
      ${key === "fpr" ? svg`<path d="M${at(budget / 100)} 42V${height - 8}" stroke=${sienna} stroke-dasharray="4 3"/>` : ""}
      ${rows.map((r, i) => {
        const v = r[key],
          lo = r[`${key}_lo` as const],
          hi = r[`${key}_hi` as const];
        const y = 65 + i * 60,
          colour = key === "fpr" && exceeds(r) ? sienna : petrol;
        return svg`<g fill=${colour}>
          ${
            v == null
              ? ""
              : svg`<path stroke=${colour} opacity=".18" stroke-width="7" d="M${x} ${y}H${at(v)}"/>
          ${lo != null && hi != null ? svg`<path stroke=${colour} stroke-width="2" d="M${at(lo)} ${y}H${at(hi)} M${at(lo)} ${y - 5}v10 M${at(hi)} ${y - 5}v10"/>` : ""}
          <circle cx=${at(v)} cy=${y} r="4"/>`
          }
          <text x=${x} y=${y + 21}>${pct(v)} · ${interval(lo, hi)}${key === "fpr" && exceeds(r) ? " · over" : ""}</text>
        </g>`;
      })}`;
  }
  return html`<svg
    viewBox="0 0 920 ${height}"
    role="img"
    aria-label="Detection and available pointwise 95% intervals"
    fill=${ink}
    font-size="13"
  >
    ${rows.map(
      (r, i) =>
        svg`<text x="2" y=${71 + 60 * i} font-weight="600">${label(r)
          .match(/.{1,31}/g)
          ?.map((part, j) => svg`<tspan x="2" dy=${j ? 16 : 0}>${part}</tspan>`)}</text>`,
    )}
    ${axis(274, "tpr", "Fakes caught")}${frozen ? axis(620, "fpr", "False alarms · dashed limit") : ""}
  </svg>`;
}

export function scatter(rows: Row[], highlight: (id: string) => void) {
  const families = unique(rows.map((r) => r.family));
  const max = Math.max(...rows.map((r) => r.median_inference_ms!), 1) * 1.08;
  const memory = Math.max(...rows.map((r) => r.peak_allocated_gb!), 1);
  const x = (r: Row) => 65 + (790 * r.median_inference_ms!) / max;
  const y = (r: Row) => 355 - 310 * r.tpr!;
  const front = frontier(rows);
  return html`<svg
    viewBox="0 0 920 ${430 + Math.ceil(families.length / 4) * 24}"
    role="group"
    aria-label="Inference speed and detection"
    fill=${ink}
    font-size="13"
  >
    <text x="4" y="17" font-weight="bold">Fakes caught</text>
    ${ticks.map(
      (v) => svg`<path stroke="#ded6cc" d="M65 ${355 - 310 * v}H855 M${65 + 790 * v} 45V355"/>
      <text x="48" y=${360 - 310 * v} text-anchor="end">${v * 100}%</text>
      <text x=${65 + 790 * v} y="382" text-anchor="middle">${(v * max).toFixed(1)}</text>`,
    )}
    <text x="460" y="406" text-anchor="middle">Median inference per clip (ms)</text>
    <polyline fill="none" stroke=${ink} stroke-dasharray="5 3" points=${front.map((r) => x(r) + "," + y(r)).join(" ")} />
    ${rows.map((r, i) => {
      const desc = `${i + 1}. ${r.detector} · ${r.median_inference_ms} ms · ${pct(r.tpr)} detection · ${r.peak_allocated_gb} GB`;
      return svg`<g class="point" role="button" tabindex="0" aria-label=${desc} @click=${() => highlight(r.model)}
        @keydown=${(e: KeyboardEvent) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            highlight(r.model);
          }
        }}>
        <title>${desc}</title><circle cx=${x(r)} cy=${y(r)} r=${Math.max(5, 19 * Math.sqrt(r.peak_allocated_gb! / memory))}
        fill=${palette[families.indexOf(r.family)]} fill-opacity=".72" stroke=${exceeds(r) ? sienna : ink} stroke-width=${exceeds(r) ? 4 : 1}/>
        <text x=${x(r) + 10} y=${y(r) - 11} stroke="white" stroke-width="3" paint-order="stroke">${i + 1}</text></g>`;
    })}
    ${families.map((f, i) => svg`<text x=${12 + (i % 4) * 225} y=${435 + 24 * Math.floor(i / 4)} fill=${palette[i]} font-weight="bold">● ${f}</text>`)}
  </svg>`;
}

export function cell(r: Row, metric: string) {
  const delta = r.fpr! - r.budget_pct! / 100;
  const v = metric === "tpr" ? r.tpr! : delta;
  const strength = metric === "tpr" ? v : Math.min(1, Math.abs(delta) / (delta < 0 ? r.budget_pct! / 100 : 0.2));
  const colour = metric === "tpr" || delta <= 0 ? petrol : sienna;
  const rgb = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  const weight = Math.round(strength * 92) / 100;
  const background =
    "rgb(" +
    rgb(colour)
      .map((n, i) => Math.round(n * weight + rgb("#faf7f3")[i] * (1 - weight)))
      .join(",") +
    ")";
  const foreground = strength > 0.65 ? "white" : ink;
  return {
    background,
    foreground,
    text: metric === "delta" ? (v > 0 ? "+" : "") + (100 * v).toFixed(2) : pct(metric === "tpr" ? v : r.fpr),
    style: `background:${background};color:${foreground}`,
  };
}

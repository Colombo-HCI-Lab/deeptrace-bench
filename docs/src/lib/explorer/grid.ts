import { html, render } from "lit-html";
import type { ExplorerData } from "../../pages/explorer.json";
import { unique } from "./records";

// Keep the server-rendered grid and dialogs intact. Match columns by their original
// indices so hidden tests never move a score under another test's heading.
export function gridFilters(data: ExplorerData) {
  const root = document.getElementById("grid-tools")!;
  const groups = data.sets.map((s) => {
    const runs = data.runs.filter((r) => r.target === s.id);
    return {
      ...s,
      language: unique([...s.langs, ...runs.flatMap((r) => r.languages.map((l) => l.name))]),
      method: unique(runs.flatMap((r) => r.methods.map((m) => m.name))),
    };
  });
  const controls = {
    modality: ["Test modality", unique<string>(groups.map((s) => s.modality))],
    datasets: ["Dataset", unique(groups.flatMap((s) => s.datasets)).sort()],
    language: ["Language", unique(groups.flatMap((s) => s.language)).sort()],
    method: ["Generator / method", unique(groups.flatMap((s) => s.method)).sort()],
  } as const;
  const keys = Object.keys(controls) as (keyof typeof controls)[];
  function apply() {
    const params = new URLSearchParams(location.search);
    const matching = groups.filter((s) =>
      keys.every((k) => {
        const val = params.get("grid_" + k);
        return !val || !controls[k][1].includes(val) || (k === "modality" ? s.modality === val : s[k].includes(val));
      }),
    );
    const ids = new Set(matching.map((s) => s.id));
    for (const table of document.querySelectorAll<HTMLTableElement>("#all-runs table.grid")) {
      const [tier, header] = table.tHead!.rows;
      const visible = Array.from(header.cells, (c) => !c.dataset.id || ids.has(c.dataset.id));
      let start = 1;
      for (const th of Array.from(tier.cells).slice(1)) {
        const span = Number((th.dataset.span ??= String(th.colSpan)));
        const n = visible.slice(start, start + span).filter(Boolean).length;
        th.hidden = !n;
        th.colSpan = n || 1;
        start += span;
      }
      const n = visible.filter(Boolean).length;
      for (const row of Array.from(table.rows).slice(1)) {
        if (row.matches(".tierrow")) row.cells[0].colSpan = n;
        else for (const c of row.cells) c.hidden = !visible[c.cellIndex];
      }
      const container = table.parentElement!;
      container.hidden = n === 1;
      (container.previousElementSibling as HTMLElement).hidden = n === 1;
    }
    const set = (key?: string, value?: string) => {
      const url = new URL(location.href);
      if (!key) keys.forEach((k) => url.searchParams.delete("grid_" + k));
      else if (value) url.searchParams.set("grid_" + key, value);
      else url.searchParams.delete("grid_" + key);
      history.replaceState(null, "", url);
      apply();
    };
    render(
      html`<div class="grid-tools">
          ${keys.map(
            (k) =>
              html`<label
                >${controls[k][0]}
                <select @change=${(e: Event) => set(k, (e.target as HTMLSelectElement).value)}>
                  <option value="" .selected=${!params.has("grid_" + k)}>All</option>
                  ${controls[k][1].map((v) => html`<option .selected=${params.get("grid_" + k) === v}>${v}</option>`)}
                </select></label
              >`,
          )} <button @click=${() => set()}>Clear grid filters</button>
        </div>
        <p role="status" class="note">
          ${ids.size} matching test sets. Filters select whole columns. Scores remain pooled. Use the explorer for language and method
          breakdowns.
        </p>`,
      root,
    );
  }
  apply();
}

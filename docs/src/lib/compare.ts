// Read the rendered grid so the filters, the static fallback and the dialog all
// use the same labels and scores. Keep column groups and tier headings aligned.
function readGrid(table: HTMLTableElement) {
  const rows = [...table.querySelectorAll<HTMLTableRowElement>("tr[data-model]")];
  const cols = [...table.querySelectorAll<HTMLTableCellElement>("th[data-id]")];
  let start = 0;
  const groups = [...table.querySelectorAll<HTMLTableCellElement>(".cg th[colspan]")].map((header) => {
    const members = cols.slice(start, start + header.colSpan);
    start += header.colSpan;
    return { header, members };
  });
  const wrap = table.parentElement!;
  const heading = wrap.previousElementSibling as HTMLElement;
  return { rows, cols, groups, wrap, heading, tiers: [...table.tBodies] };
}

function options(select: HTMLSelectElement, label: string, values: string[]) {
  const previous = select.value;
  const choices = [...new Set(values.filter(Boolean))].sort();
  select.replaceChildren(new Option(label, ""), ...choices.map((x) => new Option(x, x)));
  if (choices.includes(previous)) select.value = previous;
}

function setupDetails(section: HTMLElement) {
  const dialog = section.querySelector("dialog")!;
  for (const cell of section.querySelectorAll<HTMLTableCellElement>("td[title]")) {
    const row = cell.parentElement as HTMLTableRowElement;
    const col = cell.closest("table")!.tHead!.rows[1].cells[cell.cellIndex];
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-haspopup", "dialog");
    button.append(...cell.childNodes);
    if (!button.textContent) button.setAttribute("aria-label", cell.title);
    cell.append(button);
    button.addEventListener("click", () => {
      const lines = cell.title.split("\n");
      const label = row.cells[0].innerText + " · " + col.innerText;
      dialog.querySelector("h2")!.textContent = cell.matches(".g-run") ? lines.shift()! : label;
      dialog.querySelector(".score-data")!.replaceChildren(...lines.map((line) => {
        const p = document.createElement("p");
        p.textContent = line;
        return p;
      }));
      dialog.showModal();
    });
  }
}

export function setupComparison() {
  const section = document.getElementById("all-runs")!;
  const filters = section.querySelector("details")!;
  const form = section.querySelector("form")!;
  const [mode, dataset, language, model] = form.querySelectorAll("select");
  const [quick, pending] = form.querySelectorAll("input");
  const grids = [...section.querySelectorAll<HTMLTableElement>("table.grid")].map(readGrid);
  const rows = grids.flatMap((g) => g.rows);
  const name = (row: HTMLTableRowElement) => row.querySelector(".dname")!.textContent!;
  const label = (col: HTMLTableCellElement) => col.children[0].textContent! + (col.dataset.id!.endsWith("_quick") ? " · quick" : "");
  const scored = (row: HTMLTableRowElement, col: HTMLTableCellElement) => row.cells[col.cellIndex].matches(".g-run");
  setupDetails(section);
  filters.hidden = false;
  filters.open = document.querySelector("main")!.clientWidth > 760;
  section.querySelector<HTMLElement>(".metric-row")!.hidden = false;

  function update() {
    const candidates = rows.filter((r) => !mode.value || r.dataset.mode === mode.value);
    options(model, "All detectors", candidates.map(name));
    const active = new Set(candidates.filter((r) => !model.value || name(r) === model.value));
    const allowed = grids.flatMap((grid) => {
      const selected = grid.rows.filter((r) => active.has(r));
      return grid.cols.filter((c) => selected.length && (quick.checked || !c.dataset.id!.endsWith("_quick")) &&
        (pending.checked || selected.some((r) => scored(r, c))));
    });
    options(language, "All languages", allowed.map((c) => c.dataset.lang!));
    const byLanguage = allowed.filter((c) => !language.value || c.dataset.lang === language.value);
    options(dataset, "All datasets", byLanguage.map(label));
    const visible = new Set(byLanguage.filter((c) => !dataset.value || label(c) === dataset.value));
    let pairs = 0;
    let detectors = 0;
    for (const grid of grids) {
      const cols = grid.cols.filter((c) => visible.has(c));
      grid.wrap.hidden = grid.heading.hidden = !cols.length;
      if (!cols.length) continue;
      for (const c of grid.cols) c.hidden = !visible.has(c);
      for (const { header, members } of grid.groups) {
        const span = members.filter((c) => visible.has(c)).length;
        header.hidden = !span;
        header.colSpan = span || 1;
      }
      for (const row of grid.rows) {
        const count = cols.filter((c) => scored(row, c)).length;
        row.hidden = !active.has(row) || (!pending.checked && !count);
        if (row.hidden) continue;
        detectors++;
        pairs += count;
        for (const c of grid.cols) row.cells[c.cellIndex].hidden = c.hidden;
      }
      for (const tier of grid.tiers) {
        tier.hidden = !tier.querySelector("tr[data-model]:not([hidden])");
        tier.rows[0].cells[0].colSpan = cols.length + 1;
      }
      grid.wrap.scrollLeft = 0;
    }
    const selected = [mode.selectedOptions[0].text, model.value, language.value, dataset.value,
      quick.checked && "quick subsets", pending.checked && "unscored"];
    filters.querySelector("summary")!.textContent = "Filters · " + selected.filter(Boolean).join(" · ");
    const hint = section.dataset.metric === "eer" ? "Lower EER is better" : "Higher AUC is better";
    section.querySelector("#count")!.textContent = detectors
      ? `${pairs} scored pair${pairs === 1 ? "" : "s"} · ${detectors} detector${detectors === 1 ? "" : "s"} · ${hint}`
      : "No scores for this selection. Try including quick subsets or unscored pairs.";
  }

  const buttons = section.querySelectorAll<HTMLButtonElement>("button[data-metric]");
  function metric(value: string) {
    section.dataset.metric = value;
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.metric === value));
    const labels = value === "eer" ? ["100% error", "50%", "0% perfect"] : ["0 backwards", "0.5 chance", "1 perfect"];
    section.querySelectorAll(".ticks span").forEach((span, i) => { span.textContent = labels[i]; });
    update();
  }
  for (const button of buttons) button.addEventListener("click", () => metric(button.dataset.metric!));
  form.addEventListener("change", update);
  // The reset event fires before the browser restores the select values.
  form.addEventListener("reset", (event) => {
    event.preventDefault();
    mode.value = "audio";
    dataset.value = language.value = model.value = "";
    quick.checked = pending.checked = false;
    metric("auc");
  });
  function followGridLink() {
    if (location.hash === "#grid-speech" || location.hash === "#grid-faces") {
      form.reset();
      mode.value = location.hash === "#grid-speech" ? "audio" : "video";
      update();
    }
  }
  window.addEventListener("hashchange", followGridLink);
  update();
  followGridLink();
}

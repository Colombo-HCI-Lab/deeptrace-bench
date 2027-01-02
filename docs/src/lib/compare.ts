function setupDetails(section: HTMLElement) {
  const dialog = section.querySelector("dialog")!;
  for (const cell of section.querySelectorAll<HTMLTableCellElement>("td[title]")) {
    const row = cell.parentElement as HTMLTableRowElement;
    const col = cell.closest("table")!.tHead!.rows[1].cells[cell.cellIndex];
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-haspopup", "dialog");
    button.append(...cell.childNodes);
    if (cell.matches(".g-run")) {
      const status = document.createElement("span");
      status.className = "coverage";
      status.textContent = cell.dataset.summary ? "run" : "no file";
      button.append(status);
    }
    button.setAttribute("aria-label", cell.title);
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
      const source = dialog.querySelector<HTMLAnchorElement>(".summary-link")!;
      source.hidden = !cell.dataset.summary;
      if (cell.dataset.summary) source.href = cell.dataset.summary;
      dialog.showModal();
    });
  }
}

export function setupComparison() {
  const section = document.getElementById("all-runs")!;
  setupDetails(section);
  section.querySelector<HTMLElement>(".metric-row")!.hidden = false;

  const buttons = section.querySelectorAll<HTMLButtonElement>("button[data-metric]");
  function metric(value: string) {
    section.dataset.metric = value;
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.metric === value));
    const labels = value === "eer" ? ["100% error", "50%", "0% perfect"] : ["0 backwards", "0.5 chance", "1 perfect"];
    section.querySelectorAll(".ticks span").forEach((span, i) => { span.textContent = labels[i]; });
  }
  const initial = new URLSearchParams(location.search).get("grid");
  metric(initial === "eer" || initial === "coverage" ? initial : "auc");
  for (const button of buttons) button.addEventListener("click", () => {
    const url = new URL(location.href);
    url.searchParams.set("grid", button.dataset.metric!);
    history.replaceState(null,"",url);
    metric(button.dataset.metric!);
  });
}

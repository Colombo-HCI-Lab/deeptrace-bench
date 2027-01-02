import { cell } from "./charts";
import { unique, type Row } from "./records";

function save(text: string, type: string) {
  const link = document.createElement("a");
  link.download = "deeptrace-bench." + type;
  link.href = URL.createObjectURL(new Blob([text], { type: type === "svg" ? "image/svg+xml" : "text/csv;charset=utf-8" }));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

export function csv(rows: Row[], revision: string, url: string) {
  const records = rows.map((r) => ({ ...r, revision, url }));
  const quote = (v: unknown) => '"' + String(v ?? "").replaceAll('"', '""') + '"';
  save([Object.keys(records[0]), ...records.map(Object.values)].map((line) => line.map(quote).join(",")).join("\r\n"), "csv");
}

// Keep the figure self-contained, including warnings normally shown beside the plot.
export function figure(root: HTMLElement, title: string, rows: Row[], notes: string[], metric: string, axes?: string[]) {
  const ns = "http://www.w3.org/2000/svg";
  const doc = document.createElementNS(ns, "svg");
  const width = axes ? 245 + axes.length * 85 : 976;
  doc.setAttribute("font-family", "Arial, sans-serif");
  doc.setAttribute("fill", "#231c16");
  let y = 24;
  function text(value: string, x: number, top: number, size = 14) {
    const el = document.createElementNS(ns, "text");
    el.setAttribute("x", String(x));
    el.setAttribute("y", String(top));
    el.setAttribute("font-size", String(size));
    el.textContent = value;
    doc.append(el);
    return el;
  }
  function paragraph(line: string, size = 14) {
    const limit = Math.floor((width - 56) / (size * 0.63));
    while (line.length) {
      let end = line.length <= limit ? line.length : line.lastIndexOf(" ", limit);
      if (end <= 0) end = limit;
      text(line.slice(0, end), 28, (y += size + 6), size);
      line = line.slice(end).trimStart();
    }
  }
  paragraph(title, 20);
  y += 26;
  if (axes) {
    const map = new Map(rows.map((r) => [r.source + "/" + r.target, r]));
    axes.forEach((id, i) => {
      text(i + 1 + "  " + id, 18, y + 44 + 32 * i, 13);
      text(String(i + 1), 246 + 85 * i, y + 13);
      axes.forEach((target, j) => {
        const r = map.get(id + "/" + target);
        const box = document.createElementNS(ns, "rect");
        box.setAttribute("x", String(214 + 85 * j));
        box.setAttribute("y", String(y + 23 + 32 * i));
        box.setAttribute("width", "83");
        box.setAttribute("height", "30");
        box.setAttribute("fill", r ? cell(r, metric).background : "#eee");
        doc.append(box);
        const label = text(r ? cell(r, metric).text : "—", 255 + 85 * j, y + 44 + 32 * i, 13);
        label.setAttribute("text-anchor", "middle");
        if (r) label.setAttribute("fill", cell(r, metric).foreground);
      });
    });
    y += 32 * axes.length + 35;
  } else {
    const plot = root.querySelector("svg")!.cloneNode(true) as SVGSVGElement;
    plot.setAttribute("x", "28");
    plot.setAttribute("y", String(y));
    plot.setAttribute("width", "920");
    const height = Number(plot.getAttribute("viewBox")!.split(" ").pop());
    plot.setAttribute("height", String(height));
    doc.append(plot);
    y += height;
  }
  for (const note of notes) paragraph(note);
  const warnings = unique(
    rows.filter((r) => r.warnings).map((r) => (axes ? r.warnings : (r.generator || r.detector) + " · " + r.warnings)),
  );
  if (axes) {
    for (const id of axes) {
      const same = rows.find((r) => r.source === id && r.target === id);
      const flags = same ? same.warnings.split(" · ").filter((flag) => !flag.startsWith("calibration ")) : [];
      if (flags.length) paragraph(id + " · " + flags.join(", "), 12);
    }
  } else for (const warning of warnings) paragraph(warning, 12);
  doc.setAttribute("viewBox", `0 0 ${width} ${y + 28}`);
  doc.setAttribute("width", String(width));
  doc.setAttribute("height", String(y + 28));
  save(new XMLSerializer().serializeToString(doc), "svg");
}

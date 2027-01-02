import { html, render } from "lit-html";
import type { ExplorerData } from "../../pages/explorer.json";
import { project, unique, type Row } from "./records";
import { rates, cell, scatter } from "./charts";
import { csv, figure } from "./export";
import { evidence } from "./evidence";

const hi = "sea_spoof_hi",
  ta = "sea_spoof_ta",
  df = "df_arena_1b";
const example = {
  view: "compare",
  target: hi,
  source: ta,
  protocol: "frozen",
  budget: "5",
  detectors: "antideepfake_mms_300m,df_arena_1b,antideepfake_w2v_small",
};
const views = { compare: "Compare", transfer: "Cutoff transfer", compute: "Compute", methods: "Generators" };
const metrics = { fpr: "False alarms", tpr: "Fakes caught", delta: "Deviation (pp)" };
const options = (values: string[]) => Object.fromEntries(values.map((v) => [v, v]));

export function explore(root: HTMLElement, data: ExplorerData) {
  const { models, sets, pooled, frozen } = project(data);
  const name = (id: string) => sets.get(id)!.name;
  const labels = (ids: string[]) => Object.fromEntries(ids.map((id) => [id, name(id)]));
  const transferSets = unique(data.transfers.map((t) => t.target));
  const runsBySet = new Map(data.sets.map((s) => [s.id, data.runs.filter((r) => r.target === s.id)]));
  const languages = (id: string) =>
    unique([...sets.get(id)!.langs, ...runsBySet.get(id)!.flatMap((r) => r.languages.map((l) => l.name))]);
  let params = new URLSearchParams(location.search);
  if (!params.has("view")) Object.entries(example).forEach(([k, v]) => params.set(k, v));
  function change(patch: Record<string, string>, reset = false) {
    const grid = [...new URLSearchParams(location.search)].filter(([k]) => k.startsWith("grid"));
    if (reset) params = new URLSearchParams();
    for (const key of [...params.keys()]) if (key.startsWith("grid")) params.delete(key);
    for (const [key, value] of grid) params.set(key, value);
    if (["target", "modality", "config", "language", "protocol", "quick"].some((key) => key in patch)) {
      if (!patch.detectors) params.delete("detectors");
    }
    for (const [k, v] of Object.entries(patch)) params.set(k, v);
    draw(true);
  }
  function draw(sync = false) {
    const pick = (key: string, choices: string[], fallback = choices[0] ?? "") => {
      const request = params.get(key);
      const value = request != null && choices.includes(request) ? request : fallback;
      params.set(key, value);
      return value;
    };
    const select = (key: string, label: string, choices: Record<string, string>, extra: Record<string, string> = {}) => {
      const value = pick(key, Object.keys(choices));
      return html`<label
        >${label}<select name=${key} @change=${(e: Event) => change({ [key]: (e.target as HTMLSelectElement).value, ...extra })}>
          ${Object.entries(choices).map(([id, text]) => html`<option value=${id} .selected=${id === value}>${text}</option>`)}
        </select></label
      >`;
    };
    const view = pick("view", Object.keys(views));
    const matrix = view === "transfer",
      compute = view === "compute",
      methods = view === "methods";
    const fixed = matrix || (!methods && pick("protocol", ["frozen", "pooled"]) === "frozen");
    const budget = +pick("budget", ["5", "1"]);
    const metric = pick("measure", Object.keys(metrics)) as keyof typeof metrics;
    const mode = fixed ? "audio" : pick("modality", ["", "audio", "video", "audio_video"]);
    const quick = pick("quick", ["include", "exclude"]);
    const available = data.sets.filter(
      (s) =>
        (!mode || s.modality === mode) &&
        (!fixed || transferSets.includes(s.id)) &&
        (quick === "include" || !s.id.endsWith("_quick")) &&
        (!methods || runsBySet.get(s.id)!.some((r) => r.methods.length)),
    );
    const langs = methods ? available.flatMap((s) => s.langs) : available.flatMap((s) => languages(s.id));
    const langOptions = ["", ...unique(langs).sort()];
    const language = pick("language", langOptions);
    const targets = available.filter((s) => !language || (methods ? s.langs : languages(s.id)).includes(language)).map((s) => s.id);
    const target = pick("target", targets, targets.includes(hi) ? hi : (targets[0] ?? ""));
    const source = pick("source", transferSets, ta);
    const clean = pick("overlap", ["include", "exclude"]) === "exclude";
    const verified = pick("provisional", ["include", "exclude"]) === "exclude";
    const allowed = (r: Row) =>
      !(clean && r.warnings.includes("source overlap")) && !(verified && /no parity|direction unchecked/.test(r.warnings));
    let candidates = runsBySet.get(target) ?? [];
    const configs = unique(candidates.map((r) => r.config)).sort(
      (a, b) => candidates.filter((r) => r.config === b).length - candidates.filter((r) => r.config === a).length,
    );
    const config = pick("config", configs);
    candidates = candidates.filter((r) => r.config === config);
    if (language && !sets.get(target)?.langs.includes(language)) {
      candidates = candidates.filter((r) => r.languages.some((g) => g.name === language));
    }
    const groups = unique(candidates.flatMap((r) => r.methods.map((m) => m.name))).sort();
    const generator = pick("generator", ["", ...groups]);
    const transfers = fixed
      ? data.transfers
          .filter((t) => t.budget_pct === budget && (matrix || (t.source === source && t.target === target)))
          .map(frozen)
          .filter(allowed)
      : [];
    let rows: Row[] = fixed
      ? transfers
      : candidates
          .flatMap((r) =>
            methods
              ? r.methods.filter((m) => !generator || m.name === generator).map((m) => pooled(r, budget, "", m))
              : [pooled(r, budget, language)],
          )
          .filter(allowed);
    const devices = unique(
      rows.flatMap((r) =>
        r.hardware && (!r.evaluation_archive || r.evaluation_archive === r.run) && r.evaluation_config === config ? [r.hardware] : [],
      ),
    );
    const hardware = pick("device", devices);
    const limits = [
      ["ms", "Max median ms"],
      ["gb", "Max peak GB"],
      ["speed", "Min clips/s"],
    ] as const;
    const limit = (key: string) => Math.max(0, Number(params.get(key)) || 0);
    const before = rows.length;
    if (compute)
      rows = rows.filter(
        (r) =>
          (!r.evaluation_archive || r.evaluation_archive === r.run) &&
          r.hardware &&
          r.hardware === hardware &&
          r.evaluation_config === config &&
          r.tpr != null &&
          r.median_inference_ms != null &&
          r.peak_allocated_gb != null &&
          (!limit("ms") || r.median_inference_ms <= limit("ms")) &&
          (!limit("gb") || r.peak_allocated_gb <= limit("gb")) &&
          (!limit("speed") || (r.items_s ?? 0) >= limit("speed")),
      );
    const ids = unique(rows.map((r) => r.model));
    const modelOptions = Object.fromEntries(ids.map((id) => [id, models.get(id)!.name]));
    const detector = pick("detector", ids, ids.includes(df) ? df : (ids[0] ?? ""));
    let selected = unique((params.get("detectors") ?? "").split(","))
      .filter((id) => ids.includes(id))
      .slice(0, 4);
    if (!selected.length && !params.has("detectors")) selected = ids.slice(0, 3);
    if (matrix || methods) rows = rows.filter((r) => r.model === detector);
    if (view === "compare") {
      params.set("detectors", selected.join(","));
      rows = selected.flatMap((id) => rows.filter((r) => r.model === id));
    }
    const update = (id: string) =>
      change({ detectors: (selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]).join(",") });
    const axes = matrix ? transferSets : undefined;
    const entry = (s: string, t: string) => rows.find((r) => r.target === t && r.source === s);
    const focus = entry(source, target);
    const heading = matrix
      ? modelOptions[detector] + " · " + metrics[metric]
      : methods
        ? modelOptions[detector] + " · " + labels(targets)[target]
        : (fixed ? name(source) + " → " : "") +
          (sets.get(target)?.name ?? "No matching set") +
          (language && !sets.get(target)?.langs.length ? " · " + language : "");
    const title =
      heading + (methods ? " · overall EER cutoff" : " · " + budget + "% " + (fixed ? "calibration budget" : "per-set limit"));
    const notes = [
      methods
        ? "Each method uses the detector’s overall EER cutoff. Fake-only groups have no false-alarm estimate. No fixed-budget inference is possible from these rows."
        : fixed
          ? "Fit on genuine calibration clips, then freeze. The budget applies to calibration only. Held-out false alarms can exceed it."
          : "Best cutoff on each evaluated set or language. The achieved false-alarm rate and cutoff are unavailable at this limit. AUC and EER intervals refer to their own metrics.",
      ...(matrix
        ? ["Rows set the cutoff. Columns test it. Missing cells have no eligible published pair. Deviation is in percentage points."]
        : []),
      ...(compute
        ? [
            "Area indicates peak allocated memory. Sienna outlines mark overruns. The dashed frontier uses time and detection among eligible points. Labels follow the evidence table.",
            hardware ?? "",
            ...rows.map((r, i) => i + 1 + " · " + r.detector),
          ]
        : []),
      "Pointwise 95% intervals do not test differences between detectors. Samples include failures. Rates use scored clips only. — means unavailable.",
    ];
    const method = import.meta.env.BASE_URL.replace(/\/$/, "") + "/evaluation/#" + (fixed ? "transferring-audio-cutoffs" : "metrics");
    // Only serialize controls that affect this view. Retain independent grid filters.
    const keys = [
      "view",
      "overlap",
      "provisional",
      ...(!methods ? ["budget"] : []),
      ...(matrix ? ["measure", "detector", "source", "target"] : ["language", "target"]),
      ...(methods ? ["generator", "detector"] : matrix ? [] : ["protocol"]),
      ...(fixed ? ["source"] : ["modality", "quick"]),
      ...(view === "compare" ? ["detectors"] : []),
      ...(configs.length > 1 && (!fixed || compute) ? ["config"] : []),
      ...(compute ? ["device", "ms", "gb", "speed"] : []),
    ];
    const query = new URLSearchParams();
    for (const k of keys) if (params.get(k) || k === "detectors") query.set(k, params.get(k) ?? "");
    const href = () => location.origin + location.pathname + "?" + query + "#explorer";
    const runIds = unique(
      rows.flatMap((r) => [r.run, r.calibration_run, r.calibration_archive, r.evaluation_archive].filter(Boolean)),
    );
    const citation = [
      "DeepTrace Bench · " + title,
      "Revision " + data.revision,
      "Runs " + runIds.join(", "),
      location.origin + method,
      href(),
    ].join("\n");
    const clear = { detectors: ids.slice(0, 3).join(",") };
    const toggle = (key: string, label: string) =>
      html`<label
        ><input
          type="checkbox"
          name=${key}
          .checked=${params.get(key) === "exclude"}
          @change=${(e: Event) => change({ [key]: (e.target as HTMLInputElement).checked ? "exclude" : "include" })}
        />
        ${label}</label
      >`;
    if (sync) {
      const url = new URL(href());
      for (const [key, value] of params) if (key.startsWith("grid")) url.searchParams.set(key, value);
      history.replaceState(null, "", url.pathname + url.search + location.hash);
    }
    render(
      html`
        <div class="views">
          ${Object.entries(views).map(
            ([key, value]) =>
              html`<button
                aria-pressed=${key === view}
                @click=${() => change({ view: key, ...(key === "transfer" ? { language: "" } : {}) })}
              >
                ${value}
              </button>`,
          )}
          <a href="#all-runs">Coverage & grid ↓</a>
        </div>
        <div class="examples">
          Try an example
          <button @click=${() => change(example, true)}>Tamil → Hindi</button>
          <button @click=${() => change({ ...example, view: "transfer", detector: df }, true)}>Do cutoffs travel?</button>
          <button @click=${() => change({ ...example, view: "compute", protocol: "pooled" }, true)}>Speed vs detection</button>
          <button @click=${() => change({ view: "methods", target: "urdu_csalt", detector: "aasist" }, true)}>Urdu generators</button>
        </div>
        <div class="controls">
          ${
            matrix
              ? html`${select("detector", "Detector", modelOptions)}${select("measure", "Show", metrics)}`
              : html`
                  ${methods ? "" : select("protocol", "Threshold", { frozen: "Frozen · audio", pooled: "Per-set optimum" })}
                  ${fixed ? select("source", "Calibrate on", labels(transferSets)) : select("modality", "Test modality", { "": "All modalities", audio: "Speech", video: "Video", audio_video: "Audio + video" })}
                  ${select("language", "Test language", { "": "All languages", ...options(langOptions.slice(1)) })}
                  ${select("target", "Test set", labels(targets))}
                  ${methods ? html`${select("detector", "Detector", modelOptions)}${select("generator", "Generator / method", { "": "All methods", ...options(groups) })}` : ""}
                  ${(!fixed || compute) && configs.length > 1 ? select("config", "Evaluation configuration", Object.fromEntries(configs.map((c, i) => [c, "Group " + (i + 1) + " · " + c.split("/")[1]?.slice(0, 8) + " · " + runsBySet.get(target)!.filter((r) => r.config === c).length + " runs"]))) : ""}
                `
          }
          ${methods ? "" : select("budget", fixed ? "Calibration limit" : "False-alarm limit", { "5": "5%", "1": "1%" })}
        </div>
        <div class="checks">
          ${toggle("overlap", "Exclude source overlap")}${toggle("provisional", "Exclude unchecked runs")}
          ${fixed ? "" : toggle("quick", "Exclude quick subsets")}
        </div>
        ${
          view === "compare"
            ? html`<details class="choose">
                <summary>Choose detectors · ${selected.length} / 4</summary>
                <div class="choices">
                  ${ids.map(
                    (id) =>
                      html`<label
                        ><input
                          type="checkbox"
                          .checked=${selected.includes(id)}
                          ?disabled=${!selected.includes(id) && selected.length >= 4}
                          @change=${() => update(id)}
                        />
                        ${modelOptions[id]}</label
                      >`,
                  )}
                </div>
                <button @click=${() => change(clear)}>Select first three</button>
              </details>`
            : ""
        }
        ${
          compute
            ? html`<div class="controls">
                  ${select("device", "GPU / CPU / Torch / CUDA", options(devices))}
                  ${limits.map(
                    ([key, label]) =>
                      html`<label
                        >${label}<input
                          type="number"
                          min="0"
                          step="any"
                          placeholder="Any"
                          .value=${params.get(key) ?? ""}
                          @change=${(e: Event) => change({ [key]: (e.target as HTMLInputElement).value })}
                      /></label>`,
                  )}
                </div>
                <p class="subtle">
                  ${rows.length} of ${before} runs have matching settings, recorded costs and meet these limits. Costs describe the
                  full scoring run.
                </p>`
            : ""
        }
        ${
          rows.length
            ? html`
                <h3 aria-live="polite">${title}</h3>
                <p class="explain">${notes[0]} <a href=${method}>Method ↗</a></p>
                ${
                  matrix
                    ? html`
                        <p class="subtle">
                          ${notes[1]}
                          ${metric === "tpr" ? "Darker teal means more fakes caught." : "Sienna means over budget. Teal means within budget."}
                          Select a cell to inspect it.
                        </p>
                        <div class="scroll matrix" tabindex="0" role="region" aria-label="Cutoff transfer matrix">
                          <table>
                            <thead>
                              <tr>
                                <th>Calibrate ↓ Test →</th>
                                ${transferSets.map((t) => html`<th scope="col">${name(t)}</th>`)}
                              </tr>
                            </thead>
                            <tbody>
                              ${transferSets.map(
                                (s) =>
                                  html`<tr>
                                    <th scope="row">${name(s)}</th>
                                    ${transferSets.map((t) => {
                                      const r = entry(s, t);
                                      if (!r) return html`<td title="Unavailable or excluded">—</td>`;
                                      const c = cell(r, metric);
                                      return html`<td>
                                        <button
                                          style=${c.style}
                                          aria-pressed=${r === focus}
                                          aria-label=${name(s) + " to " + name(t) + " · " + c.text + (r.warnings.includes("source overlap") ? " · source overlap" : "")}
                                          @click=${() => change({ source: s, target: t })}
                                        >
                                          ${c.text}${r.warnings.includes("source overlap") ? "*" : ""}
                                        </button>
                                      </td>`;
                                    })}
                                  </tr>`,
                              )}
                            </tbody>
                          </table>
                        </div>
                        <p class="warning">
                          * Source overlap.
                          ${unique(rows.flatMap((r) => r.warnings.split(" · ")).filter((x) => x && !x.includes("AUC") && !x.includes("source overlap") && !x.includes("speakers"))).join(" · ")}.
                          Inspect each pair for pooled shortcut checks and speaker counts.
                        </p>
                        ${
                          focus
                            ? html`<h4 aria-live="polite">${name(source)} → ${name(target)}</h4>
                                ${evidence([focus], data.revision)}`
                            : html`<p role="status">Selected pair unavailable or excluded. Choose a filled cell.</p>`
                        }
                      `
                    : html`
                        <div class="scroll plot" tabindex="0" role="region" aria-label="Performance figure">
                          ${compute ? scatter(rows, (id) => root.querySelector<HTMLElement>("#row-" + rows.findIndex((r) => r.model === id))?.focus()) : rates(rows, fixed, budget)}
                        </div>
                        ${compute ? html`<p class="subtle">${notes[1]} Overruns, cross-corpus tests and unchecked runs are excluded from the frontier.</p>` : ""}
                        ${evidence(rows, data.revision, compute)}
                      `
                }
                <p class="subtle">
                  ${notes.at(-1)} ${fixed ? "Shortcut AUCs describe pooled sets. " : ""}Evaluation rules are provisional.
                </p>
                <div class="actions">
                  <button @click=${() => csv(rows, data.revision, href())}>Export CSV</button>
                  <button @click=${() => figure(root, title, rows, [...notes, "DeepTrace Bench · " + data.revision], metric, axes)}>
                    Export SVG
                  </button>
                  <button
                    @click=${async () => {
                      const status = root.querySelector("#copy-status")!;
                      try {
                        await navigator.clipboard.writeText(href());
                        status.textContent = "Link copied";
                      } catch {
                        status.textContent = "Copy the URL from the citation below.";
                      }
                    }}
                  >
                    Copy link</button
                  ><span role="status" id="copy-status"></span>
                </div>
                <details class="cite">
                  <summary>Cite this comparison</summary>
                  <textarea aria-label="Citation" readonly rows="6" .value=${citation}></textarea>
                </details>
              `
            : html`<p role="status">
                No eligible results.
                ${view === "compare" && ids.length ? "Choose detectors for this set." : "Change the filters or try a guided example."}
              </p>`
        }
      `,
      root,
    );
  }
  draw();
}

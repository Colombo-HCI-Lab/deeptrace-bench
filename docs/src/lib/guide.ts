// The guided pages (the Timeline, Results, How it works): findings sliced out of progress.md,
// results.md and method.md by heading, joined with status.json, and the diverging AUC colour
// scale. The Markdown stays the source; these pages only lay it out.
import { existsSync, readFileSync } from "node:fs";
import { markdownToHtml } from "satteri";
import { WRITEUPS, links, rewrite } from "./links.mjs";
import { mdLabels } from "./nav";
import { D, dur, estimate, int } from "./status";

const base = import.meta.env.BASE_URL;

// Kept in step with site.css (--paper, --tint, --good, --bad).
export const PAPER = "#fdfcfa";
export const TINT = "#f5f1ec";
export const GOOD = "oklch(0.47 0.07 220)";
export const BAD = "oklch(0.47 0.14 45)";
// The stepped scale: neutral tint near 0.5, then four bins each way, petrol above chance and
// sienna below. Lightness and chroma per bin.
const BIN_L = [0, 0.9, 0.79, 0.57, 0.47];
const BIN_C = [0, 0.35, 0.6, 0.9, 1];
const POS = [0.07, 220];
const NEG = [0.14, 45];

// Short names for the evalsets the findings talk about, with what each holds.
export const EV: Record<string, [string, string]> = {
  urdu_csalt: ["Urdu CSALT", "Urdu"],
  banglafake: ["BanglaFake", "Bengali"],
  bangla_voices: ["Bangla voices", "Bengali"],
  indictts_challenge: ["IndicTTS", "16 languages"],
  indicsynth_hi: ["IndicSynth Hindi", "Hindi"],
  indicsynth_bn: ["IndicSynth Bengali", "Bengali"],
  indicsynth_ur: ["IndicSynth Urdu", "Urdu"],
  indicsynth_pa: ["IndicSynth Punjabi", "Punjabi"],
  indicsynth_gu: ["IndicSynth Gujarati", "Gujarati"],
  indicsynth_kn: ["IndicSynth Kannada", "Kannada"],
  indicsynth_ml: ["IndicSynth Malayalam", "Malayalam"],
  indicsynth_mr: ["IndicSynth Marathi", "Marathi"],
  indicsynth_or: ["IndicSynth Odia", "Odia"],
  indicsynth_sa: ["IndicSynth Sanskrit", "Sanskrit"],
  indicsynth_ta: ["IndicSynth Tamil", "Tamil"],
  indicsynth_te: ["IndicSynth Telugu", "Telugu"],
  mavos_dd_hi_audio: ["MAVOS-DD audio", "Hindi"],
  mlaad_bn: ["MLAAD Bengali", "Bengali"],
  mlaad_hi: ["MLAAD Hindi", "Hindi"],
  mlaad_si: ["MLAAD Sinhala", "Sinhala"],
  speechfake_bn: ["SpeechFake Bengali", "Bengali"],
  speechfake_hi: ["SpeechFake Hindi", "Hindi"],
  speechfake_ml: ["SpeechFake Malayalam", "Malayalam"],
  speechfake_mr: ["SpeechFake Marathi", "Marathi"],
  speechfake_ta: ["SpeechFake Tamil", "Tamil"],
  bd_grf6: ["BD-GRF6", "Bengali"],
  asvspoof2019_la_eval: ["ASVspoof 2019 LA", "English"],
  in_the_wild: ["In-the-Wild", "English"],
  deepfake_eval_2024_audio: ["Deepfake-Eval-2024", "Multilingual"],
  hidf_video: ["HiDF", "Faces"],
  mavos_dd_hi_video: ["MAVOS-DD video", "Hindi"],
  mavos_dd_hi_av: ["MAVOS-DD audio-visual", "Hindi"],
  mavos_dd_de_video: ["MAVOS-DD German video", "German"],
  mavos_dd_de_av: ["MAVOS-DD German audio-visual", "German"],
};

type Kind = "bad" | "mid" | "good";
interface Group {
  label: string;
  title: string;
  kind: Kind;
  models: string[];
}
// The grid's row groups. Speech is grouped by what each detector was trained on (the three tiers
// results.md describes), faces by what each detector looks at, since nearly all trained on FF++.
export const SPEECH: Group[] = [
  { label: "Fails", title: "Trained only on English spoofing data (ASVspoof 2019), no pretrained front end", kind: "bad", models: ["aasist", "aasist_l"] },
  {
    label: "Uneven",
    title: "Multilingual pretrained front end, trained on ASVspoof (AASIST3 also on MLAAD)",
    kind: "mid",
    models: ["xlsr_aasist", "xlsr_sls", "xlsr_mamba", "nes2net_x", "aasist3"],
  },
  {
    label: "Near ceiling",
    title: "Post-trained on large multilingual collections of real and fake speech",
    kind: "good",
    models: ["antideepfake_w2v_small", "antideepfake_mms_300m", "df_arena_500m", "df_arena_1b"],
  },
];
export const FACES: Group[] = [
  { label: "Foundation", title: "Vision foundation models, lightly tuned on FF++", kind: "mid", models: ["gend", "gend_pe_l", "effort", "forensics_adapter"] },
  { label: "Temporal", title: "Face or mouth clips over time, trained on FF++", kind: "mid", models: ["realforensics", "ftcn", "lipforensics", "fakestormer"] },
  {
    label: "Frame CNN",
    title: "Single face crops, CNNs trained on FF++",
    kind: "mid",
    models: ["sbi", "laa_net", "xception", "efficientnet_b4", "ucf", "core", "recce", "f3net", "ffd", "srm", "spsl"],
  },
  { label: "DFDC", title: "Trained on DFDC instead of FF++", kind: "mid", models: ["dfdc_b7", "genconvit"] },
  { label: "Audio-visual", title: "Read the voice and the face together", kind: "mid", models: ["havic", "avh_align", "avad", "lipfd"] },
  { label: "MAVOS-DD", title: "Trained on MAVOS-DD's other languages, so they know most of its generators", kind: "mid", models: ["tall_mavos", "avff_mavos", "mrdf_mavos"] },
  { label: "AI images", title: "Generic AI-image detectors, trained on GAN images", kind: "mid", models: ["univfd", "npr"] },
  { label: "AI video", title: "Detectors of generated video, reading whole frames", kind: "mid", models: ["demamba", "d3"] },
];

const fmt3 = (x: number) => x.toFixed(3);
const pct = (x: number) => {
  const v = 100 * x;
  return (v < 10 ? v.toFixed(1) : String(Math.round(v))) + "%";
};
const pos = (v: number, lo = 0, hi = 1) => (100 * Math.max(0, Math.min(1, (v - lo) / (hi - lo)))).toFixed(2) + "%";
const cap = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);
const plain = (s: string) =>
  String(s || "").replace(/\*\*/g, "").replace(/`/g, "").replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").trim();
export const evName = (id: string) => (EV[id] ? EV[id][0] : id);
const runs = new Map(D.runs.map((r) => [`${r.model}|${r.evalset}`, r]));
const name = (id: string) => D.models.find((m) => m.id === id)?.name ?? id;

export interface Tone {
  bg: string;
  fg: string;
  solid: string;
}

export function tone(v: number): Tone {
  const d = Math.max(-1, Math.min(1, (v - 0.5) / 0.5));
  const k = Math.abs(d);
  const b = k < 0.2 ? 0 : k < 0.5 ? 1 : k < 0.8 ? 2 : k < 0.94 ? 3 : 4;
  const solid = d >= 0 ? GOOD : BAD;
  if (!b) return { bg: TINT, fg: "var(--ink)", solid };
  const [c, h] = d >= 0 ? POS : NEG;
  return { bg: `oklch(${BIN_L[b]} ${(c * BIN_C[b]).toFixed(3)} ${h})`, fg: b >= 3 ? PAPER : "var(--ink)", solid };
}

// Snippets of a doc, rendered with the docs' own link rules.
const md = (text: string) => (text.trim() ? mdLabels(markdownToHtml(text, { mdastPlugins: [links({ base })] }).html) : "");
// The same, for a table cell or a phrase: no paragraph around it.
const mdi = (text: string) => md(text).replace(/^\s*<p>([\s\S]*)<\/p>\s*$/, "$1");

// ---------- Markdown slicing ----------
interface Part {
  title: string;
  text: string;
}
function split(body: string, level: number): Part[] {
  const re = new RegExp(`^${"#".repeat(level)} (.+)$`, "gm");
  const heads: { title: string; start: number; end: number }[] = [];
  let m;
  while ((m = re.exec(body))) heads.push({ title: m[1].trim(), start: m.index, end: m.index + m[0].length });
  return heads.map((h, i) => ({
    title: h.title,
    text: body.slice(h.end, i + 1 < heads.length ? heads[i + 1].start : body.length).trim(),
  }));
}
const section = (parts: Part[], re: RegExp) => parts.find((s) => re.test(s.title)) ?? { title: "", text: "" };
const paras = (t: string) =>
  t
    .split(/\n\s*\n/)
    .map((p) => p.trim())
    .filter(Boolean);
// The paragraphs of a section, without its lists and tables.
const prose = (t: string) =>
  paras(t)
    .filter((p) => !/^(\||[-*] |\d+\. )/.test(p))
    .join("\n\n");
// The items of the lists in a section, continuation lines joined.
function items(text: string): string[] {
  const out: string[][] = [];
  let cur: string[] | null = null;
  for (const l of text.split("\n")) {
    const m = l.match(/^(?:[-*]|\d+\.)\s+(.*)$/);
    if (m) {
      cur = [m[1]];
      out.push(cur);
    } else if (cur && /^\s+\S/.test(l)) cur.push(l.trim());
    else if (l.trim()) cur = null;
  }
  return out.map((a) => a.join(" "));
}

// "**Label.** Body" -> { label, rest }. Run-on bold phrases keep their grammar: a parenthetical
// or a lower-case continuation joins the label, and "**X**, the thing, is ..." becomes "The thing
// is ...".
function lead(s: string) {
  const m = s.match(/^\*\*(.+?)\*\*\s*([\s\S]*)$/);
  if (!m) return { label: "", rest: s };
  let label = plain(m[1]).replace(/[.:]$/, "");
  let rest = m[2];
  const par = rest.match(/^(\([^)]*\))\s*[,.:;]?\s*/);
  if (par) {
    label += " " + plain(par[1]);
    rest = rest.slice(par[0].length);
  } else if (/^[a-z]/.test(rest)) {
    const e = rest.match(/^([^.;:]*?)[.;:](\s+|$)/);
    if (e) {
      label += " " + plain(e[1]);
      rest = rest.slice(e[0].length);
    }
  }
  const comma = rest.startsWith(",");
  rest = rest.replace(/^[,.:;]\s*/, "");
  if (comma) rest = rest.replace(/^([^,.;()]+),\s+(?=(?:is|are|was|were|has|have|still|can|will)\b)/, "$1 ");
  if (/^[a-z]/.test(rest)) rest = cap(rest);
  return { label, rest };
}

function tables(text: string) {
  const out: string[][] = [];
  let block: string[] | null = null;
  for (const l of text.split("\n")) {
    if (/^\s*\|/.test(l)) {
      if (!block) out.push((block = []));
      block.push(l);
    } else block = null;
  }
  const cells = (l: string) =>
    l
      .trim()
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((c) => c.trim());
  return out.map((b) => ({ head: cells(b[0]), rows: b.slice(2).map(cells) }));
}

export interface HeatCell {
  text: string;
  bg: string;
  fg: string;
  title: string;
}
// A table of AUCs from the doc, each cell on the shared scale.
function heat(t: { head: string[]; rows: string[][] } | undefined) {
  if (!t) return { first: "", cols: [] as { name: string; range: string }[], rows: [] as { name: string; cells: HeatCell[] }[] };
  const names = t.head.slice(1).map(plain);
  const vals = t.rows.map((r) => r.slice(1).map((c) => parseFloat(plain(c))));
  return {
    first: plain(t.head[0]),
    cols: names.map((n, j) => {
      const col = vals.map((v) => v[j]).filter(Number.isFinite);
      return { name: n, range: col.length ? `${Math.min(...col).toFixed(2)}–${Math.max(...col).toFixed(2)}` : "" };
    }),
    rows: t.rows.map((r, i) => ({
      name: plain(r[0]),
      cells: vals[i].map((v, j) => {
        const ok = Number.isFinite(v);
        const c = ok ? tone(v) : { bg: "transparent", fg: "var(--muted)" };
        return { text: ok ? v.toFixed(3) : "·", bg: c.bg, fg: c.fg, title: `${plain(r[0])} · ${names[j]}: AUC ${ok ? v.toFixed(3) : "n/a"}` };
      }),
    })),
  };
}

const badge = (kind: Kind) => (kind === "mid" ? "badge mid" : `badge ${kind}`);

// ---------- Progress ----------
export function buildProgress(body: string) {
  const secs = split(body, 2);
  const standT = section(secs, /^Where things stand/).text;
  const timeline = split(section(secs, /^Timeline/).text, 3).map((s, i) => {
    const m = s.title.match(/^(\d{4}-\d{2}-\d{2})\s*[:·]\s*(.*)$/) ?? [null, "", s.title];
    const ps = paras(s.text);
    const ci = ps.findIndex((p) => /^Commits?\b/.test(p));
    const commits = ci >= 0 ? ps.splice(ci, 1)[0] : "";
    return { date: m[1], title: cap(m[2]), latest: i === 0, commits: md(commits), body: md(ps.join("\n\n")) };
  });
  return {
    asOf: standT.match(/As of (\d{4}-\d{2}-\d{2})/)?.[1] ?? "",
    stand: items(standT)
      .map(lead)
      .map((b) => ({ label: b.label, body: md(b.rest) })),
    timeline,
    next: items(section(secs, /^Next/).text)
      .map(lead)
      .map((b, i) => ({ n: i + 1, label: b.label, body: md(b.rest), now: i === 0 })),
  };
}
export type Progress = ReturnType<typeof buildProgress>;

// ---------- At a glance: every detector on every dataset ----------
// Group rows by detector input. Include a test in both grids if both have results on it.
// A scored quick subset sits right after its full set. Rows and columns come from the runs in
// status.json, so a newly scored detector or evalset shows up without an edit here: a detector in no
// group lands in "Other", and an evalset outside COL_ORDER sorts after the known ones of its kind.
// Known columns in reading order.
const COL_ORDER = [
  "asvspoof2019_la_eval",
  "in_the_wild",
  "deepfake_eval_2024_audio",
  "urdu_csalt",
  "banglafake",
  "bangla_voices",
  "indictts_challenge",
  "indicsynth_hi",
  "indicsynth_bn",
  "indicsynth_ur",
  "indicsynth_pa",
  "indicsynth_gu",
  "indicsynth_kn",
  "indicsynth_ml",
  "indicsynth_mr",
  "indicsynth_or",
  "indicsynth_sa",
  "indicsynth_ta",
  "indicsynth_te",
  "mavos_dd_hi_audio",
  "hidf_video",
  "mavos_dd_hi_video",
  "mavos_dd_hi_av",
  "mlaad_bn",
  "mlaad_hi",
  "mlaad_si",
  "bd_grf6",
];
// Extra column labels for sets outside the shared evaluation list.
export const GRID_NAMES: Record<string, [string, string]> = {
  ...EV,
  fakeavceleb_audio: ["FakeAVCeleb audio", "English"],
  fakeavceleb_video: ["FakeAVCeleb video", "English"],
  fakeavceleb_av: ["FakeAVCeleb AV", "English"],
  indeepfake_audio: ["InDeepFake audio", ""],
  indeepfake_video: ["InDeepFake video", ""],
  indeepfake_av: ["InDeepFake AV", ""],
  genvideo_val: ["GenVideo-Val", ""],
  counterfactual_t2v: ["Counterfactual", ""],
  ffpp_test: ["FF++", "Faces · c23 test"],
  celeb_df_v2_test: ["Celeb-DF v2", "English"],
  celeb_df_pp_test: ["Celeb-DF++", "Faces"],
  av_deepfake1m_audio: ["AV-Deepfake1M audio", "English"],
  av_deepfake1m_video: ["AV-Deepfake1M video", "English"],
  av_deepfake1m_av: ["AV-Deepfake1M AV", "English"],
  fakeavceleb: ["FakeAVCeleb", "English"],
  dfplatter_sample: ["DF-Platter", "Faces"],
  indeepfake: ["InDeepFake", "Faces"],
  indiface: ["INDIFACE", "Faces"],
  sea_spoof_hi: ["SEA-Spoof Hindi", "Hindi"],
  sea_spoof_ta: ["SEA-Spoof Tamil", "Tamil"],
};
const GRIDS = [
  { id: "speech", title: "Speech", audio: true, groups: SPEECH },
  { id: "faces", title: "Faces, and faces with their voices", audio: false, groups: FACES },
];

export interface GridCell {
  kind: "run" | "trained" | "na" | "todo" | "probe";
  text: string;
  eer?: string;
  style?: string;
  title: string;
  summary?: string;
  overlap?: boolean;
  home?: boolean;
}

// A quick subset takes its full set's name, marked "quick".
const colName = (ev: string): [string, string] => {
  const full = ev.replace(/_quick$/, "");
  if (full !== ev && GRID_NAMES[full]) return [GRID_NAMES[full][0], "quick"];
  return GRID_NAMES[ev] ?? [ev, ""];
};

// Why the detectors that read voice and face together skip a face-only column. The first map names
// the column that scores the same dataset with its sound. Sound tracks checked 2026-12-26 on samples.
const WITH_VOICE: Record<string, string> = {
  av_deepfake1m_video_quick: "av_deepfake1m_av_quick",
  fakeavceleb: "fakeavceleb_av_quick",
  fakeavceleb_video_quick: "fakeavceleb_av_quick",
  indeepfake: "indeepfake_av_quick",
  indeepfake_video_quick: "indeepfake_av_quick",
  mavos_dd_hi_video: "mavos_dd_hi_av",
  mavos_dd_hi_video_quick: "mavos_dd_hi_av_quick",
  mavos_dd_de_video_quick: "mavos_dd_de_av_quick",
};
// What is known about a detector that trained on a dataset the guard refuses it on. "Trained on
// it" isn't the whole story: which of its clips were seen decides whether the rest could be scored.
const SEEN: Record<string, string> = {
  havic:
    "HAVIC trained on a random 70% of FakeAVCeleb. Its authors didn't publish which clips, so we can't leave them out, and a score here could look better than it should.",
  mrdf_mavos:
    "MRDF probably trained on FakeAVCeleb: its authors started from an already trained MRDF without naming its data, and the original MRDF's examples all use this set. We can't tell which clips it saw, so it isn't scored here.",
  tall_mavos:
    "TALL-Swin probably trained on FF++: its authors started from an already trained TALL without naming its data. We can't tell which clips it saw, so it isn't scored here.",
};
const NO_SOUND = "These clips have no sound, and this detector compares the voice with the face.";
const FACE_ONLY: Record<string, string> = {
  ffpp_test: NO_SOUND,
  celeb_df_v2_test: NO_SOUND,
  indiface: NO_SOUND,
  celeb_df_pp_test: "The real clips have no sound, so this detector has no real voice to compare with the face.",
  genvideo_val: "Almost none of these clips have sound, and this detector compares the voice with the face.",
  counterfactual_t2v_quick:
    "The real clips have sound but two of the four generators make silent video, so missing sound alone would mark a fake.",
};

function skipReason(id: string, ev: string): string {
  const av = WITH_VOICE[ev];
  if (av) {
    if (D.cells[`${id}|${av}`] === "guard") {
      if (!SEEN[id]) throw new Error(`guide.ts: say what is known about ${id} training on ${av}`);
      return SEEN[id];
    }
    const smaller = av.endsWith("_quick") && !ev.endsWith("_quick") ? " on a smaller sample" : "";
    if (runs.has(`${id}|${av}`))
      return `Scored${smaller} in the ${colName(av).join(" ").trim()} column instead. This column only counts changes to the face, not the voice.`;
  }
  const why = FACE_ONLY[ev] ?? FACE_ONLY[ev.replace(/_quick$/, "")];
  if (!why) throw new Error(`guide.ts: no reason why ${id} skips ${ev}`);
  return why;
}

function buildGrid() {
  const trainedOn = (modelId: string, ev: string) => {
    const m = D.models.find((x) => x.id === modelId);
    const names = D.datasets.filter((d) => d.evalsets.includes(ev)).map((d) => d.name);
    return !!m && names.some((n) => m.trained_on.includes(n));
  };
  const cell = (id: string, ev: string): GridCell => {
    const m = D.models.find((x) => x.id === id);
    const e = D.evalsets.find((x) => x.id === ev);
    const r = runs.get(`${id}|${ev}`);
    const trained = trainedOn(id, ev);
    if (r) {
      const t = tone(r.auc);
      // EER on the same scale, lower is better: 0 colours like a perfect AUC.
      const e = tone(1 - r.eer);
      const path = `/results/${r.run_id}/summary.json`;
      const summary = existsSync(".." + path) ? rewrite(path, base) : undefined;
      // A published summary can include a detection rate missing from the site data.
      const detection = r.tpr_at_fpr05 ?? (summary
        ? JSON.parse(readFileSync(".." + path, "utf8")).overall.tpr_at_fpr05
        : null);
      return {
        kind: "run",
        summary,
        text: fmt3(r.auc),
        eer: pct(r.eer),
        style: `--bg-auc: ${t.bg}; --fg-auc: ${t.fg}; --bg-eer: ${e.bg}; --fg-eer: ${e.fg}`,
        overlap: r.flags.includes("source overlap"),
        home: trained,
        title: [
          `${name(id)} on ${colName(ev)[0]}${colName(ev)[1] ? ` (${colName(ev)[1]})` : ""}`,
          `AUC ${fmt3(r.auc)} (95% ${fmt3(r.auc_lo)}–${fmt3(r.auc_hi)})`,
          `EER ${pct(r.eer)} (95% ${pct(r.eer_lo)}–${pct(r.eer_hi)})`,
          detection == null ? "" : `Fakes caught at up to 5% false alarms: ${(100 * detection).toFixed(1)}%`,
          `Sample: ${int(r.n_real)} real and ${int(r.n_fake)} fake`,
          `Scored: ${int(r.n - r.n_failed)} of ${int(r.n)} (${int(r.n_failed)} failed)`,
          r.wall_s ? `Wall time ${dur(r.wall_s)}` : "",
          trained ? "Trained on its train split, scored on the held-out eval split" : "",
          r.flags.length ? `Caveats: ${r.flags.join(", ")}` : "",
          ...r.reasons,
          r.run_id,
        ]
          .filter(Boolean)
          .join("\n"),
      };
    }
    // The guard's verdict, not the dataset name: a train split doesn't rule out its test split.
    if (D.cells[`${id}|${ev}`] === "guard")
      return { kind: "trained", text: "trained", title: SEEN[id] ?? "Trained on this dataset, so it isn't scored here" };
    const audio = (x?: string) => x === "audio";
    if (D.cells[`${id}|${ev}`] === "na" || (m && e && audio(m.modality) !== audio(e.modality)))
      return { kind: "na", text: "–", title: skipReason(id, ev) };
    const t = m && e ? estimate(m, e) : null;
    const gpu = t == null ? "" : `: about ${dur(t)} of GPU time for ${int(e!.size!.items)} clips`;
    return { kind: "todo", text: "·", title: `Not run yet${gpu}` };
  };
  // Facts for a row header, from the catalog: what it is, its pretraining, its training data.
  const rowFacts = (id: string) => {
    const m = D.models.find((x) => x.id === id);
    const t = m?.training ?? [];
    const list = (xs: string[]) => (xs.length > 3 ? `${xs.slice(0, 3).join(", ")} and ${xs.length - 3} more` : xs.join(", "));
    return [m?.architecture ?? "", list(t.filter((x) => x.level === "pretrain").map((x) => x.name)) || "none", list(t.filter((x) => x.level !== "pretrain").map((x) => x.name))];
  };
  const evalset = (id: string) => D.evalsets.find((x) => x.id === id);
  const kindOf = (id: string) => {
    const e = evalset(id);
    if (e?.role === "in_the_wild") return "wild";
    return e?.role === "reproduction" ? "repro" : e?.role === "control" ? "control" : e?.pairing === "cross_corpus" ? "cross" : "zero";
  };
  // What simple features alone score on a set, shown above the detectors' scores.
  const probeCell = (id: string): GridCell => {
    if (id === "deepfake_eval_2024_audio")
      return { kind: "na", text: "–", title: "Evaluation only. The shortcut probe trains a classifier." };
    const p = evalset(id)?.probe;
    if (p?.audible != null)
      return {
        kind: "probe",
        text: fmt3(p.audible),
        title: `Loudness, silence, clip length and frequency spread alone tell real from fake at AUC ${fmt3(p.audible)}.\nWith the file's sample rate, which detectors never see: ${fmt3(p.all)}`,
      };
    const why = p
      ? `Only probed with the file's sample rate included, which detectors never see: AUC ${fmt3(p.all)}`
      : "The shortcut probe hasn't been run on this set";
    return { kind: "na", text: "–", title: why };
  };
  // Column groups in reading order.
  const COL_GROUPS: Record<string, [number, string]> = {
    repro: [0, "Reproduction"],
    zero: [1, "Zero-shot"],
    cross: [2, "Cross-corpus"],
    control: [3, "Control · not South Asian"],
    wild: [4, "In the wild · international"],
  };
  const at = (id: string) => {
    const full = id.replace(/_quick$/, "");
    return COL_ORDER.includes(full) ? COL_ORDER.indexOf(full) : COL_ORDER.length;
  };
  // Sorts by full set, so a quick subset lands right after it.
  const full = (id: string) => id.replace(/_quick$/, "");

  return GRIDS.map((grid) => {
    const mine = (modality?: string) => (modality === "audio") === grid.audio;
    const models = D.models.filter((m) => mine(m.modality) && D.runs.some((r) => r.model === m.id)).map((m) => m.id);
    const tested = new Set(D.runs.filter((r) => models.includes(r.model)).map((r) => r.evalset));
    const ids = D.evalsets.map((e) => e.id).filter((id) => tested.has(id));
    const rank = (id: string) => COL_GROUPS[kindOf(id)][0];
    const cols = ids.sort((a, b) => rank(a) - rank(b) || at(a) - at(b) || full(a).localeCompare(full(b)) || a.localeCompare(b));
    const colGroups: { label: string; span: number }[] = [];
    for (const id of cols) {
      const label = COL_GROUPS[kindOf(id)][1];
      const last = colGroups[colGroups.length - 1];
      if (last?.label === label) last.span++;
      else colGroups.push({ label, span: 1 });
    }
    const grouped = new Set(grid.groups.flatMap((g) => g.models));
    const other = models.filter((id) => !grouped.has(id));
    const groups = [...grid.groups, ...(other.length ? [{ label: "Other", title: "Not grouped yet", kind: "mid" as Kind, models: other }] : [])];
    return {
      id: grid.id,
      title: grid.title,
      colGroups,
      cols: cols.map((id) => {
        const [name, sub] = colName(id);
        return { id, name, sub };
      }),
      probe: grid.audio ? cols.map(probeCell) : null,
      groups: groups
        .map((g) => ({
          label: g.label,
          title: g.title,
          badge: badge(g.kind),
          rows: g.models
            .filter((id) => models.includes(id))
            .map((id) => {
              const [type = "", built = "", trained = ""] = rowFacts(id);
              const noParity = D.runs.some((r) => r.model === id && r.flags.includes("no parity check"));
              return { id, name: name(id), type, built, trained, noParity, cells: cols.map((ev) => cell(id, ev)) };
            }),
        }))
        .filter((g) => g.rows.length),
      span: cols.length + 1,
    };
  });
}

// ---------- Results ----------
// The sections laid out by hand below. Any other section of results.md (a round's write-up, say)
// still shows, as prose in the doc's order, since this page is the doc's only home on the site.
const RESULTS_LAID_OUT = [
  /^Read this first/,
  /^Experiments/,
  /^The datasets/,
  /^Insights/,
  /^Reproductions/,
  /^Audio: South Asian/,
  /^What the results can/,
];
// A heading's anchor, as the docs' Markdown makes it, so links like results.md#<heading> land.
const anchor = (title: string) =>
  plain(title)
    .toLowerCase()
    .replace(/[^\p{L}\p{N} -]/gu, "")
    .replace(/ /g, "-");

// The sections of results.md. Its own #anchors go through the link rules too, since each may show on
// another page (WRITEUPS in links.mjs).
const resultsSections = (body: string) => split(body.replaceAll("](#", "](results.md#"), 2);
// A write-up's title where the page it sits on would make its own misleading: Evaluation rules has a
// Shortcut probe section of its own.
const RETITLE: Record<string, string> = { "the-shortcut-probe": "What the shortcut probe found" };
// The write-ups that close a section of the doc they show on (its heading), rather than follow the doc.
const WITHIN: Record<string, string> = {
  "generator-level-contamination-check": "contamination-verdicts",
  "the-shortcut-probe": "shortcut-probe",
};

// The write-ups shown on one page, by its path.
export const writeups = (body: string, page: string) =>
  resultsSections(body)
    .map((s) => ({ id: anchor(s.title), s }))
    .filter(({ id }) => WRITEUPS[id as keyof typeof WRITEUPS] === page)
    .map(({ id, s }) => ({ id, title: RETITLE[id] ?? plain(s.title), within: WITHIN[id] ?? "", body: md(s.text) }));

// The parts of results.md with a layout of their own on another page: the test sets on Datasets, the
// reproductions on Models and the experiments on the Timeline.
export function buildTestSets(body: string) {
  const dsT = section(resultsSections(body), /^The datasets/).text;
  const dsTable = tables(dsT)[0];
  return {
    head: (dsTable?.head ?? []).map(plain),
    rows: (dsTable?.rows ?? []).map((r) => r.map(plain)),
    note: md(prose(dsT)),
  };
}

export function buildReproductions(body: string) {
  // The audio table and its notes come first; each ### subsection after them (video) shows as markdown.
  const repAll = section(resultsSections(body), /^Reproductions/).text;
  const repT = repAll.split(/^### /m)[0];
  const more = split(repAll, 3).map((s) => ({ title: plain(s.title), body: md(s.text) }));
  const rt = tables(repT)[0];
  const num = (s: string) => {
    const m = s.match(/(\d+(?:\.\d+)?)%/);
    return m ? parseFloat(m[1]) : null;
  };
  const rows = (rt ? rt.rows : []).map((r) => {
    const ours = num(r[2]);
    const pub = num(r[4]);
    const d = ours != null && pub != null ? ours - pub : null;
    return {
      model: plain(r[0]),
      evalset: plain(r[1]),
      eer: plain(r[2]),
      auc: plain(r[3]),
      published: plain(r[4]),
      diff: d == null ? "·" : `${d > 0.005 ? "+" : d < -0.005 ? "−" : "±"}${Math.abs(d).toFixed(2)}`,
    };
  });
  return { rows, body: md(prose(repT)), more };
}

export function buildExperiments(body: string) {
  // Each row of the experiments table becomes a card: solid once it has runs, dashed while planned.
  const expT = section(resultsSections(body), /^Experiments/).text;
  const expRows = tables(expT)[0]?.rows ?? [];
  return {
    intro: md(paras(expT)[0] ?? ""),
    cards: expRows.map((r) => {
      const [id, title = ""] = plain(r[0]).split(/:\s*/);
      const status = plain(r[4]);
      const kind = /provisional/i.test(status) ? "prov" : /\bdone\b/i.test(status) ? "run" : "plan";
      const chip = kind === "prov" ? "Provisional" : kind === "plan" ? "Planned" : /^done\b/i.test(status) ? "Done" : "Partly done";
      return { id, title: cap(title), q: plain(r[1]), status, kind, chip };
    }),
    after: md(paras(expT).slice(1).filter((p) => !p.startsWith("|")).join("\n\n")),
  };
}

export function buildResults(body: string) {
  const secs = resultsSections(body);
  const ids = secs.map((s) => anchor(s.title));
  const lost = Object.keys(WRITEUPS).filter((id) => !ids.includes(id));
  if (lost.length) throw new Error("No such section in results.md, fix WRITEUPS in links.mjs: " + lost.join(", "));
  const get = (re: RegExp) => section(secs, re).text;
  const more = secs
    .filter((s) => !RESULTS_LAID_OUT.some((re) => re.test(s.title)) && !(anchor(s.title) in WRITEUPS))
    .map((s) => ({ id: anchor(s.title), title: plain(s.title), body: md(s.text) }));

  const grids = buildGrid();
  // A run can cross modalities, e.g. audio detectors on an audio-visual test.
  const shown = new Set<string>();
  for (const grid of grids) {
    for (const row of grid.groups.flatMap((group) => group.rows)) {
      row.cells.forEach((cell, i) => {
        if (cell.kind === "run") shown.add(row.id + "|" + grid.cols[i].id);
      });
    }
  }
  for (const pair of runs.keys()) {
    if (!shown.has(pair)) throw new Error("Missing run in Results: " + pair);
  }
  const insights = items(get(/^Insights/))
    .map(lead)
    .map((b, i) => ({ n: i + 1, label: b.label, body: md(b.rest) }));

  const firstT = get(/^Read this first/);
  const first = items(firstT)
    .map(lead)
    .map((b) => ({ label: b.label, body: md(b.rest) }));

  const audio = split(get(/^Audio: South Asian/), 3);
  const sub = (re: RegExp) => section(audio, re);
  const langS = sub(/^Language matters/);
  const langP = paras(langS.text).filter((p) => !p.startsWith("|"));
  const notes = audio
    .filter((s) => !/^(Three tiers|Language matters)/.test(s.title))
    .map((s) => ({ id: anchor(s.title), title: plain(s.title), body: md(s.text) }));

  // HiDF's rates by group, for the featured finding.
  const raceT = tables(get(/^Video: HiDF/)).find((t) => /group/i.test(t.head[0]));
  if (!raceT) throw new Error("No table by group under Video: HiDF in results.md");
  const race = { head: raceT.head.map(plain), rows: raceT.rows.map((r) => r.map(plain)) };

  return {
    asOf: firstT.match(/as of (\d{4}-\d{2}-\d{2})/)?.[1] ?? D.built,
    first,
    grids,
    insights,
    lang: { id: anchor(langS.title), title: plain(langS.title), ...heat(tables(langS.text)[0]), intro: md(langP[0] ?? ""), after: md(langP.slice(1).join("\n\n")) },
    notes,
    race,
    gaps: md(get(/^What the results can/)),
    more,
  };
}

// ---------- How it works ----------
export function buildMethod(body: string) {
  const secs = split(body, 2);
  const first = body.search(/^## /m);
  const rows = (re: RegExp, i = 0) => tables(section(secs, re).text)[i]?.rows ?? [];
  const repoLink = (cell: string) => {
    const path = (cell.match(/`([^`]+)`/)?.[1] ?? "").replace(/\/$/, "");
    return /^[\w./-]+$/.test(path) && path !== "DTB_ROOT" ? path : "";
  };
  return {
    lede: mdi(prose(first > 0 ? body.slice(0, first) : body)),
    plain: md(section(secs, /^In plain words/).text),
    steps: rows(/^The pipeline/).map((r, i) => ({
      kicker: `${i + 1} · ${plain(r[1])}`,
      title: plain(r[0]),
      body: mdi(r[2]),
      writes: mdi(r[3]),
    })),
    scripts: rows(/^The pipeline/, 1).map((r) => ({ name: mdi(r[0]), body: mdi(r[1]) })),
    after: md(prose(section(secs, /^The pipeline/).text)),
    checks: rows(/^The checks/).map((r) => ({ title: plain(r[0]), body: mdi(r[1]) })),
    terms: split(section(secs, /^Key terms/).text, 3).map((g) => ({
      id: anchor(g.title),
      title: plain(g.title),
      rows: (tables(g.text)[0]?.rows ?? []).map((r) => ({ term: plain(r[0]), body: mdi(r[1]) })),
    })),
    repo: rows(/^The repo/).map((r) => ({ label: plain(r[0]), path: repoLink(r[0]), body: mdi(r[1]) })),
  };
}

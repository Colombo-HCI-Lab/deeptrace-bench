// The status data build_site.py writes (src/reference/status.json, from status.collect), its
// types, and the lookups and formatting every status table shares.
import raw from "../reference/status.json";

export type Modality = "audio" | "video" | "audio_video" | "image";

export interface Paper {
  title: string | null;
  year: number | null;
  citations: number | null;
  venue: string | null;
  url: string;
}

export interface Profile {
  params: number;
  gflops_per_unit: number | null;
  ms_per_unit: number;
  ms_per_item: number;
  units_per_item: number;
  unit: string;
  peak_memory_gb: number | null;
  gpu: string;
  precision: string;
}

// A headline number the authors report for the released weights; evalset when we score that set too.
export interface Published {
  test: string;
  metric: string;
  value: string;
  source: string;
  cite: string;
  evalset?: string;
}

export interface Model {
  id: string;
  name: string;
  modality: Modality;
  adapter: boolean;
  blocked: boolean;
  summary: string | null;
  why: string | null;
  // Kinds of fake in its training data (FakeType ids) and what it looks at.
  catches: string[];
  cue: string | null;
  paper: Paper | null;
  published: Published[];
  trained_on: string[];
  parity: { evalset: string; items: number; max_abs_diff: number } | null;
  profile: Profile | null;
  licence: string;
  architecture: string | null;
  description: string | null;
  input: string | null;
  training: { name: string; level: "pretrain" | "train" | "finetune"; split: string | null }[];
}

// How to get a dataset (reference.how_to_get); steps and catch are Markdown.
export interface Access {
  page: string | null;
  steps: string | null;
  applicant: string | null;
  state: "not_requested" | "waiting" | "granted" | "refused" | null;
  date: string | null;
  catch: string | null;
  command: string | null;
}

export interface Dataset {
  id: string;
  name: string;
  modality: Modality;
  role: string;
  status: string;
  access: Access;
  languages: string[];
  summary: string | null;
  why: string | null;
  licence: string;
  contains: string[];
  // Kinds of fake it holds (FakeType ids); [] for real only, null when untagged.
  fakes: string[] | null;
  generators: string[] | null;
  annotations: string[] | null;
  format: string | null;
  notes: string | null;
  // Features the manifest fills in, from the full build or a sample; null before any build.
  recorded: ["full" | "sample", string[]] | null;
  // Languages the full build holds, when it records them: a partial download shows here.
  languages_held: string[] | null;
  scale: string | null;
  paper: Paper | null;
  evalsets: string[];
}

export interface Evalset {
  id: string;
  modality: Modality;
  role: string;
  pairing: "same_corpus" | "cross_corpus";
  status: string;
  size: { items: number; windows?: number } | null;
  // The shortcut probe's AUC on all its features, and without the file's sample rate.
  probe: { all: number; audible: number | null } | null;
}

export interface Run {
  model: string;
  evalset: string;
  run_id: string;
  n: number;
  n_real: number;
  n_fake: number;
  n_failed: number;
  auc: number;
  auc_lo: number;
  auc_hi: number;
  eer: number;
  eer_lo: number;
  eer_hi: number;
  tpr_at_fpr05: number | null;
  reasons: string[];
  flags: string[];
  wall_s: number | null;
  // Measured while scoring (telemetry, since 2026-10-27); null for runs before it.
  compute: RunCompute | null;
}

export interface RunCompute {
  items_per_s: number | null;
  windows_per_s: number | null;
  realtime_factor: number | null;
  cuda_max_allocated_gb: number | null;
  gpu_util_mean: number | null;
  energy_wh: number | null;
  energy_wh_per_1k_items: number | null;
  gpu: string | null;
}

// A kind of fake, defined once in catalog.yaml: what it changes and what it leaves behind.
export interface FakeType {
  id: string;
  label: string;
  modality: "video" | "audio" | "any";
  changed: string;
  trace: string;
}

export interface Status {
  built: string;
  eval_status: string;
  citations_checked: string | null;
  fake_types: FakeType[];
  models: Model[];
  datasets: Dataset[];
  // Markdown, from catalog.yaml: what the roster lacks, and what was looked at and left out.
  gaps: string[];
  not_added: { why: string; datasets: string }[];
  evalsets: Evalset[];
  cells: Record<string, "na" | "guard">;
  runs: Run[];
}

export const D = raw as unknown as Status;

export const runs = new Map(D.runs.map((r) => [`${r.model}|${r.evalset}`, r]));
export const models = new Map(D.models.map((m) => [m.id, m]));
export const evalsets = new Map(D.evalsets.map((e) => [e.id, e]));
export const nRuns = (m: Model) => D.runs.filter((r) => r.model === m.id).length;

// One audio window is AASIST's 64,600 samples at 16 kHz, about 4 s.
export const WINDOW_S = 64600 / 16000;

// Model-only time for a full evalset: audio from its 4 s windows, video from its clips.
export function estimate(m: Model, e: Evalset): number | null {
  const p = m.profile;
  const size = e.size;
  if (!p || !size) return null;
  if (m.modality === "audio") return size.windows ? (size.windows * p.ms_per_unit) / 1000 : null;
  return (size.items * p.ms_per_item) / 1000;
}

// GPU seconds for a round amount of input: an hour of audio, or 1,000 videos.
export const bulkCost = (m: Model): number | null =>
  !m.profile ? null : m.modality === "audio" ? ((3600 / WINDOW_S) * m.profile.ms_per_unit) / 1000 : m.profile.ms_per_item;
export const bulkOf = (mod: Modality) => (mod === "audio" ? "an hour of audio" : "1,000 videos");

export const fmt = (x: number, d = 3) => x.toFixed(d);
export const pct = (x: number) => (100 * x).toFixed(1) + "%";
export const int = (x: number) => Math.round(x).toLocaleString("en-US");
export const params = (n: number) =>
  n >= 1e9
    ? (n / 1e9).toFixed(2) + " B"
    : n >= 1e7
      ? (n / 1e6).toFixed(0) + " M"
      : n >= 1e6
        ? (n / 1e6).toFixed(1) + " M"
        : (n / 1e3).toFixed(0) + " K";
export const dur = (s: number) =>
  s < 90
    ? Math.max(1, Math.round(s)) + " s"
    : s < 5400
      ? Math.round(s / 60) + " min"
      : s < 172800
        ? (s / 3600).toFixed(1) + " h"
        : (s / 86400).toFixed(1) + " days";
export const ms = (x: number) => (x < 10 ? x.toFixed(1) + " ms" : Math.round(x) + " ms");

export const LANG: Record<string, string> = {
  hi: "Hindi", en: "English", bn: "Bengali", ta: "Tamil", mr: "Marathi", ml: "Malayalam",
  te: "Telugu", ur: "Urdu", or: "Odia", kn: "Kannada", gu: "Gujarati", sa: "Sanskrit",
  si: "Sinhala", pa: "Punjabi", ne: "Nepali", as: "Assamese", mni: "Manipuri", doi: "Dogri",
  brx: "Bodo",
};
export const ACCESS: Record<string, string> = {
  open: "Open download", click_through: "Accept terms online", request: "On request",
  deferred: "Deferred", dead: "Unavailable",
};
export const ROLE: Record<string, string> = {
  south_asian: "South Asian", reproduction: "Reproduction", control: "Control", real_reference: "Real reference",
  in_the_wild: "In the wild",
};
export const MOD: Record<string, string> = {
  audio: "Audio", video: "Video", audio_video: "Audio-visual", image: "Image",
};

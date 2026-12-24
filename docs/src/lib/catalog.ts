// Models and Datasets: an index page each (model-catalog/, dataset-catalog/) and a page per model
// and per dataset, all from status.json. The descriptions behind them live in
// src/reference/catalog.yaml.
import { D, evalsets, type Dataset, type FakeType, type Model, type Run } from "./status";

const base = import.meta.env.BASE_URL;

export const MODALITIES = ["audio", "video", "audio_video"] as const;
export const ROLES = ["south_asian", "reproduction", "control", "real_reference", "in_the_wild", "pipeline_test"] as const;
export const ROLE_LABEL: Record<string, string> = {
  south_asian: "South Asian",
  reproduction: "Reproduction",
  control: "Control",
  real_reference: "Real reference",
  in_the_wild: "In the wild",
  pipeline_test: "Pipeline tests only",
};
// What each role is for, under its heading in the dataset index.
export const ROLE_ABOUT: Record<string, string> = {
  south_asian: "The target: South Asian languages, faces or both.",
  reproduction: "Not South Asian: they check our adapters against published numbers and settle score direction.",
  control: "Not South Asian: the same generators in another language, to tell a South Asian drop apart from a hard kind of fake.",
  real_reference: "Real speech or faces only, as the real half for fake-only sets or to count false alarms.",
  in_the_wild: "Deepfakes collected where they circulated.",
  pipeline_test: "Prove the code runs; never reported.",
};
export const LEVEL: Record<string, string> = { pretrain: "pretrained on", train: "trained on", finetune: "fine-tuned on" };
// South Asian languages in the order the language matrix shows them: most-spoken first, then
// the two the project is after (Nepali, Sinhala), then the rest.
export const SA_LANGS = ["hi", "bn", "ur", "ta", "te", "mr", "gu", "kn", "ml", "pa", "or", "as", "ne", "si", "sa", "mni", "doi", "brx"];
// The manifest features the dataset index tabulates, as reference.py names them.
export const FEATURES = ["generator", "language", "speaker or face id", "source identity of each fake", "gender", "age", "race", "sub-corpus", "official split"];

// Kinds of fake in catalog.yaml's order: video first, then audio, then "not stated".
export const FAKE_TYPES: FakeType[] = D.fake_types;
export const FAKE = new Map(FAKE_TYPES.map((t) => [t.id, t]));
// A licence without its parenthesised caveat, for the index tables; the entry page has it in full.
export const shortLicence = (licence: string) => licence.split(" (")[0];

export const byName = <T extends { name: string }>(a: T, b: T) => a.name.localeCompare(b.name, "en", { sensitivity: "base" });

export const MODELS: Model[] = MODALITIES.flatMap((mod) => D.models.filter((m) => m.modality === mod).sort(byName));
export const DATASETS: Dataset[] = ROLES.flatMap((role) => D.datasets.filter((d) => d.role === role).sort(byName));

export const modelHref = (id: string) => `${base}model-catalog/${id}/`;
export const datasetHref = (id: string) => `${base}dataset-catalog/${id}/`;

export const modelRuns = (id: string): Run[] =>
  D.runs.filter((r) => r.model === id).sort((a, b) => order(a.evalset) - order(b.evalset) || a.evalset.localeCompare(b.evalset));
// Reproduction sets first, then the South Asian ones.
const order = (evalset: string) => (evalsets.get(evalset)?.role === "reproduction" ? 0 : 1);
export const southAsianRuns = (id: string) => modelRuns(id).filter((r) => evalsets.get(r.evalset)?.role === "south_asian");
export const datasetRuns = (d: Dataset): Run[] =>
  D.runs.filter((r) => d.evalsets.includes(r.evalset)).sort((a, b) => a.evalset.localeCompare(b.evalset) || b.auc - a.auc);

// Where a dataset stands today: in hand (built in the store build_site.py read, or scored on any
// machine), a sample, or what it takes to get it.
export function holding(d: Dataset): { key: "full" | "sample" | "open" | "granted" | "request" | "dead"; label: string } {
  if (d.recorded?.[0] === "full" || datasetRuns(d).length) {
    const held = d.languages_held?.filter((l) => d.languages.includes(l)).length ?? d.languages.length;
    return { key: "full", label: held < d.languages.length ? `in hand: ${held} of ${d.languages.length} languages` : "in hand" };
  }
  if (d.status === "dead") return { key: "dead", label: "unavailable" };
  if (d.recorded?.[0] === "sample") return { key: "sample", label: "sample only" };
  if (d.access.state === "refused") return { key: "dead", label: "refused" };
  if (d.access.state === "granted") return { key: "granted", label: "access granted" };
  if (d.access.state === "waiting") return { key: "request", label: "waiting for reply" };
  if (d.access.state) return { key: "request", label: "not requested" };
  return { key: "open", label: d.status === "deferred" ? "deferred" : d.status === "click_through" ? "accept terms" : "open" };
}

// The project's own request, in words; null for a dataset that needs none.
export function requestLine({ state, date }: Dataset["access"]): string | null {
  if (!state) return null;
  if (state === "not_requested") return "Not requested yet";
  return state === "waiting" ? `Requested ${date}, waiting for a reply` : `${state === "granted" ? "Granted" : "Refused"} ${date}`;
}

// What we hold of one language of a dataset: a full build may cover only some of its languages.
export function holdingIn(d: Dataset, lang: string) {
  const h = holding(d);
  if (h.key !== "full" || !d.languages_held || d.languages_held.includes(lang)) return h;
  return { key: "open" as const, label: "not downloaded" };
}

// The previous and next entries of a catalog, for the foot of each entry's page.
export function siblings<T extends { id: string; name: string }>(list: T[], id: string, href: (id: string) => string) {
  const i = list.findIndex((x) => x.id === id);
  const at = (k: number) => (list[i + k] ? { label: list[i + k].name, href: href(list[i + k].id) } : null);
  return { prev: at(-1), next: at(1) };
}

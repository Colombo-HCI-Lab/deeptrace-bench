// One doc as the site shows it: its rendered HTML cut into top-level blocks, so figures can sit
// between them (FIGS in figures.ts), and its sections.
import { getEntry } from "astro:content";
import { NOTES } from "./links.mjs";
import { RENAME, groupOf, mdLabels } from "./nav";

export interface Block {
  html: string;
  // A heading's id, so a figure can be placed after it.
  id: string;
}
export interface Section {
  href: string;
  text: string;
}

const VOID = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"]);

// The top-level elements of well-formed HTML, as rendered from Markdown.
export function blocksOf(html: string): Block[] {
  const out: Block[] = [];
  const tag = /<!--[\s\S]*?-->|<(\/?)([a-zA-Z][\w:-]*)\b[^>]*?(\/?)>/g;
  let depth = 0;
  let start = -1;
  let m;
  while ((m = tag.exec(html))) {
    if (!m[2]) continue;
    const name = m[2].toLowerCase();
    const closing = m[1] === "/";
    const selfClosing = m[3] === "/" || VOID.has(name);
    if (!closing && depth === 0) start = m.index;
    if (closing) depth--;
    else if (!selfClosing) depth++;
    if (depth === 0 && start >= 0) {
      const h = html.slice(start, m.index + m[0].length);
      const id = /^<h[1-6]\b/i.test(h) ? (h.match(/^<h[1-6][^>]*\bid="([^"]+)"/i)?.[1] ?? "") : "";
      out.push({ html: h, id });
      start = -1;
    }
  }
  return out;
}

const text = (html: string) =>
  html
    .replace(/<[^>]+>/g, "")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .trim();
async function rendered(slug: string) {
  const entry = await getEntry("docs", slug);
  if (!entry?.rendered) throw new Error(`no rendered doc ${slug}`);
  return { entry, blocks: blocksOf(mdLabels(entry.rendered.html)) };
}

export async function docView(slug: string) {
  const { entry, blocks } = await rendered(slug);
  const sections: Section[] = blocks.filter((b) => /^<h2\b/.test(b.html) && b.id).map((b) => ({ href: `#${b.id}`, text: text(b.html) }));
  return {
    slug,
    title: RENAME[slug] ?? entry.data.title,
    description: entry.data.description,
    group: groupOf(slug),
    blocks,
    sections,
  };
}

// A heading's blocks, itself first, up to the next heading of its level or above.
export function under(blocks: Block[], id: string): Block[] {
  const i = blocks.findIndex((b) => b.id === id);
  if (i < 0) throw new Error(`no heading #${id}`);
  const level = Number(blocks[i].html[2]);
  const n = blocks.slice(i + 1).findIndex((b) => /^<h[1-6]\b/.test(b.html) && Number(b.html[2]) <= level);
  return n < 0 ? blocks.slice(i) : blocks.slice(i, i + 1 + n);
}

// A model's porting notes from models.md, and the other models they cover; null when it has none.
export async function portingNotes(model: string): Promise<{ html: string; shared: string[] } | null> {
  const { blocks } = await rendered("models");
  const per = under(blocks, "per-model");
  const heads = per.filter((b) => /^<h3\b/.test(b.html)).map((b) => b.id);
  const odd = [...heads.filter((h) => !(h in NOTES)), ...Object.keys(NOTES).filter((h) => !heads.includes(h))];
  if (odd.length) throw new Error(`models.md's porting notes and NOTES in links.mjs disagree: ${odd.join(", ")}`);
  const hit = Object.entries(NOTES).find(([, ids]) => ids.includes(model));
  if (!hit) return null;
  const html = under(per, hit[0]).slice(1).map((b) => b.html).join("\n");
  return { html, shared: hit[1].filter((id) => id !== model) };
}

// What the sidebar lists under Models and Datasets, on every page.
export async function railSections(id: string): Promise<Section[]> {
  if (id === "model-catalog") {
    // Models sets its own tables among the sections of models.md; Per model shows on each model's page.
    const [why, ...rest] = (await docView("models")).sections.filter((s) => s.href !== "#per-model");
    const repro = { href: "#reproductions", text: "Reproductions" };
    return [{ href: "#all-models", text: "All models" }, why, { href: "#compute-cost", text: "Compute cost" }, ...rest.flatMap((s) => (s.href === "#parity" ? [s, repro] : [s]))];
  }
  if (id === "dataset-catalog") {
    return [
      { href: "#all-datasets", text: "All datasets" },
      { href: "#the-datasets", text: "Test sets" },
      { href: "#gaps", text: "Gaps worth knowing" },
      { href: "#kinds", text: "Kinds of fake" },
      { href: "#languages", text: "South Asian languages" },
      { href: "#features", text: "What each records" },
      { href: "#checked-but-not-added", text: "Checked but not added" },
    ];
  }
  return [];
}

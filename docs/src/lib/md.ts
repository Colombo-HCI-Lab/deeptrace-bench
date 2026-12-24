// Markdown from the configs and catalog.yaml, which reach the pages through status.json: rendered
// like a doc, so its links are rewritten and checked the same way.
import { markdownToHtml } from "satteri";
import { links } from "./links.mjs";

const mdastPlugins = [links({ base: import.meta.env.BASE_URL })];

// One paragraph, without its <p>.
export const inline = (text: string): string =>
  markdownToHtml(text, { mdastPlugins }).html.trim().replace(/^<p>([\s\S]*)<\/p>$/, "$1");

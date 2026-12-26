# The site

The public site at <https://colombo-hci-lab.github.io/deeptrace-bench/>: the guided pages and every doc, built with [Astro](https://astro.build) and published by `.github/workflows/pages.yml` on every push to `main` that touches `docs/`.

```bash
npm ci            # once, needs Node 22.12 or later
npm run dev       # http://localhost:4321/deeptrace-bench/
npm run build     # into dist/; fails on a broken link or anchor
```

If the build reports a broken link on a page you didn't change, usually after pulling a change that moves pages, delete `.astro/`, `node_modules/.astro/` and `dist/` and build again: the cached pages still carry the old links.

- `src/content/docs/*.md`: the docs. Front matter carries `title` and `description`; the layout prints the title, so a doc has no H1. Where a doc sits in the nav is set in `src/lib/nav.ts`, not in the doc. Link another doc as `evaluation.md#metrics` and a repo file as `/configs/eval/default.yaml`.
- `src/reference/status.json` and `src/content/docs/catalog.md`: written by `uv run scripts/build_site.py` from the store. Don't edit them; the descriptions they draw on are in `src/reference/catalog.yaml`.
- `src/pages/`: every page has one address. `index.astro` is the home page: a short introduction, then the Timeline (from `progress.md`). The other guided pages are `results.astro` and `method.astro` (how it works); `model-catalog/` (Models) and `dataset-catalog/` are an index each and a page per model and per dataset, built from `status.json` through `src/lib/catalog.ts`. Models also lays out `models.md`: its sections sit on the index around the cost tables, and each porting note under Per model shows on the pages of the models it covers (`NOTES` in `src/lib/links.mjs`); `[slug].astro` renders every other doc at the site root (`/<slug>/`). `docs/index.astro` forwards `/docs/` home, as `timeline.astro` does `/timeline/`, and `docs/[slug].astro` forwards the docs' old `/docs/<slug>/` addresses to their pages, as `progress.astro`, `models.astro` and `inventory.astro` forward theirs.
- `src/lib/guide.ts`: what Results, Progress and How it works take from `results.md`, `progress.md` and `method.md`, sliced by heading. Keep those docs' H2 and H3 titles, the `- **Label.** body` form of their lists and `method.md`'s tables. The Timeline opens with Where things stand, under the introduction in `index.astro`. The Results views preserve section anchors, including links into the detailed analyses. The comparison grid includes every recorded pair, even when detector and test modalities differ. The build fails if a pair disappears. Links to `results.md`, `progress.md` and `method.md` land on the guided pages, which are those docs' only pages: a section of `results.md` with no layout of its own shows there as prose, so add sections freely but don't expect a separate full-text page. Docs merged into others are in `MOVED` in `src/lib/links.mjs`: their old addresses redirect, and the build refuses a link to one.
- `src/lib/report.ts` and `src/components/ResearchReport.astro` define the featured findings. Every chart shows at once: the site has no filters. Keep the HiDF table’s GenD FPR cell for the Indian group in the form `**28%** (25/90)`. The text quotes the exact count. Speech charts read scores and source-overlap flags from the aggregate runs.
- `src/components/Compare.astro` and `src/lib/compare.ts` show every scored pair in two tables, speech and faces, switch them between AUC and EER, and expose cell details by keyboard, touch and mouse. Detectors and test sets with no scores are left out.
- `src/components/Sidebar.astro`: the one sidebar every page shares, built from `NAV` in `src/lib/nav.ts`; `src/layouts/Base.astro` places it, tracks the section in view, and puts it in a Menu on narrow screens. It reads the same on every page: section links (`railSections` in `src/lib/docs.ts`) are always expanded.
- `src/styles/site.css`: the design tokens and shared styles.

# The site

The public site at <https://colombo-hci-lab.github.io/deeptrace-bench/>: the overview, the guided pages and every doc, built with [Astro](https://astro.build) and published by `.github/workflows/pages.yml` on every push to `main` that touches `docs/`.

```bash
npm ci            # once, needs Node 22.12 or later
npm run dev       # http://localhost:4321/deeptrace-bench/
npm run build     # into dist/; fails on a broken link or anchor
```

- `src/content/docs/*.md`: the docs. Front matter carries `title` and `description`; the layout prints the title, so a doc has no H1. Where a doc sits in the nav is set in `src/lib/nav.ts`, not in the doc. Link another doc as `models.md#parity` and a repo file as `/configs/eval/default.yaml`.
- `src/reference/status.json` and `src/content/docs/catalog.md`: written by `uv run scripts/build_site.py` from the store. Don't edit them; the descriptions they draw on are in `src/reference/catalog.yaml`.
- `src/pages/`: every page has one address. `index.astro` is the home page, an overview drawn from `method.md`'s In plain words, `progress.md`'s Where things stand and the first three Insights of `results.md`. The guided pages are `timeline.astro` (from `progress.md`), `results.astro` and `method.astro` (how it works); `compute.astro`, `model-catalog/` and `dataset-catalog/` (an index each and a page per model and per dataset, from `status.json` through `src/lib/catalog.ts`) are built from `status.json` at build time; `[slug].astro` renders every other doc at the site root (`/<slug>/`). `docs/index.astro` forwards `/docs/` home, and `docs/[slug].astro` forwards the docs' old `/docs/<slug>/` addresses to their pages, as `progress.astro` and `inventory.astro` forward theirs.
- `src/lib/guide.ts`: what the overview, Results, Progress and How it works take from `results.md`, `progress.md` and `method.md`, sliced by heading. Keep those docs' H2 and H3 titles, the `- **Label.** body` form of their lists and `method.md`'s tables. The home page's finding cards are the first three Insights, so keep the strongest first. The Results page leads with three of `results.md`'s sections: `## The datasets` (a table), `## The detectors` (a table whose first column is the model id in a code span, giving each grid row its type, backbone and training data) and `## Insights` (a numbered `**Label.** evidence` list); the grid itself is built from `status.json`, so it follows every rebuild. Links to `results.md`, `progress.md` and `method.md` land on the guided pages, which are those docs' only pages: a section of `results.md` with no layout of its own shows there as prose, so add sections freely but don't expect a separate full-text page. Docs merged into others are in `MOVED` in `src/lib/links.mjs`: their old addresses redirect, and the build refuses a link to one.
- `src/components/Sidebar.astro`: the one sidebar every page shares, built from `NAV` in `src/lib/nav.ts`; `src/layouts/Base.astro` places it, tracks the section in view, and puts it in a Menu on narrow screens.
- `src/styles/site.css`: the design tokens and shared styles.

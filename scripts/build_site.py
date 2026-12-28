"""Rebuild the site's data: the status page's numbers and the model and dataset reference.

Examples:
    uv run scripts/build_site.py
    uv run scripts/build_site.py --citations   # also refresh citation counts first

Writes docs/src/reference/status.json, which the Astro site in docs/ renders into the status
page at build time, and regenerates docs/src/content/docs/catalog.md from the same data. Also
rebuilds results/group_gaps.csv from published group tables. Needs DTB_ROOT for summaries
and manifests.
``--citations`` looks up every paper in docs/src/reference/catalog.yaml on Semantic Scholar and
rewrites results/citations.json; without it the last saved counts are used.
"""

from __future__ import annotations

import argparse
import sys

from deeptrace_bench import reference
from deeptrace_bench.eval.fairness import published_gaps
from deeptrace_bench.paths import PUBLISHED_RESULTS_DIR, REPO_ROOT
from deeptrace_bench.registry import Registry
from deeptrace_bench.status import collect, fetch_citations, load_catalog, write_data

SITE = REPO_ROOT / "docs" / "src"
DATA = SITE / "reference" / "status.json"
REFERENCE = SITE / "content" / "docs" / "catalog.md"


def main() -> int:
    """Collect the status and write it for the site."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--citations", action="store_true", help="refresh citation counts")
    args = parser.parse_args()
    registry = Registry.load()
    if args.citations:
        found = fetch_citations(load_catalog(registry))
        print(f"{len(found['papers'])} papers found on {found['source']}")
    data = collect(registry)
    gaps = published_gaps(data["runs"], PUBLISHED_RESULTS_DIR, registry.eval.metrics["min_group_n"])
    gaps.to_csv(PUBLISHED_RESULTS_DIR / "group_gaps.csv", index=False)
    write_data(DATA, data)
    REFERENCE.write_text(reference.render(data))
    print(f"{'model':<16} {'evalset':<22} {'n':>7} {'auc':>6}  flags")
    for r in data["runs"]:
        flags = ", ".join(r["flags"])
        print(f"{r['model']:<16} {r['evalset']:<22} {r['n']:>7} {r['auc']:>6.3f}  {flags}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

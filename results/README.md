# Published results

Aggregate tables only: run summaries (`<run_id>/summary.json`), per-group metrics (`<run_id>/by_<attribute>.csv`) and manifest summaries (`manifests/<dataset>.json`, counts and a content hash), written by `scripts/evaluate.py --publish` and `scripts/setup_datasets.py --manifest`; parity checks (`parity/<model>.json`, `scripts/parity.py`); compute profiles (`profile/<model>.json`, `scripts/profile_models.py`); and citation counts for the papers in `docs/catalog.yaml` (`citations.json`, `scripts/build_site.py --citations`).

Nothing here names an item. Per-item scores, manifests and per-subject tables stay in `DTB_ROOT`, and the pre-commit hook refuses tables with an `item_id` or `rel_path` column.

`group_gaps.csv` is rebuilt by `uv run scripts/build_site.py` from the current published runs. It lists the groups with the highest false-positive rate and their [gap against the rest](../docs/src/content/docs/evaluation.md#metrics). Ties have separate rows. Rates and gaps are fractions. Keep the pairing and contamination verdict with each result.

New evaluations store the scored real count and false positives in each group table and the comparisons in `summary.json` under `group_gaps`. For older tables, the builder checks which integer counts match the recorded failures, FPR, FNR and accuracy. It checks totals against the run and stops if the counts are ambiguous.

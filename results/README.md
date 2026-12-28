# Published results

Aggregate tables only: run summaries (`<run_id>/summary.json`), per-group metrics (`<run_id>/by_<attribute>.csv`) and manifest summaries (`manifests/<dataset>.json`, counts and a content hash), written by `scripts/evaluate.py --publish` and `scripts/setup_datasets.py --manifest`; parity checks (`parity/<model>.json`, `scripts/parity.py`); compute profiles (`profile/<model>.json`, `scripts/profile_models.py`); and citation counts for the papers in `docs/catalog.yaml` (`citations.json`, `scripts/build_site.py --citations`).

Nothing here names an item. Per-item scores, manifests and per-subject tables stay in `DTB_ROOT`, and the pre-commit hook refuses tables with an `item_id` or `rel_path` column.

`group_gaps.csv` is rebuilt by `uv run scripts/build_site.py` from the current published runs. It lists the groups with the highest false-positive rate and their [gap against the rest](../docs/src/content/docs/evaluation.md#metrics). Ties have separate rows. Rates and gaps are fractions. Keep the pairing and contamination verdict with each result.

New evaluations store the scored real count and false positives in each group table and the comparisons in `summary.json` under `group_gaps`. For older tables, the builder checks which integer counts match the recorded failures, FPR, FNR and accuracy. It checks totals against the run and stops if the counts are ambiguous.

The [uncertainty guide](../docs/src/content/docs/evaluation.md#uncertainty-in-false-alarm-gaps) explains the 95% intervals in both files. `group_gaps.csv` includes the fixed-threshold check. To regenerate `group_gap_bootstrap.csv`, run `uv run scripts/bootstrap_gaps.py --archive <archive> --workers 4` after building the site data. This requires the full HiDF and FakeAVCeleb manifests in the store and per-item results under the archive’s `runs/` or the store’s `results/`. The script uses 2,000 paired draws with seed 0, lists unavailable runs and refuses to remove runs when the local archive is incomplete. Match rows by `run_id`, `attribute` and `group`. Use the joint limits when comparing detectors.

## What drives false alarms

Run `uv run scripts/bootstrap_gaps.py --archive <archive> --workers 4 --drivers` to regenerate [gap_drivers.csv](gap_drivers.csv) from the same inputs. The [analysis](../docs/src/content/docs/evaluation.md#checking-what-drives-a-gap) keeps the comparison group fixed across models. Each row is one full run. Rates and differences are fractions.

| Columns | Meaning |
| --- | --- |
| `first_*`, `second_*` | HiDF base prefixes c and f, respectively. On FakeAVCeleb these are original interviews and genuine video paired with cloned speech. Counts give scored real clips and false positives for the named group and the pooled rest. |
| `gap`, `adjusted`, `removed` | Observed gap, gap after matching the base mix or keeping only originals, and observed minus adjusted. The suffixes `_lo` and `_hi` give joint 95% limits separately for each quantity. A negative change means the adjustment increases the signed gap. |
| `rank_probability` | Probability that a randomly chosen real clip in the group scores higher than one in the rest, with half credit for ties. Also reported within each file family or track combination. |
| `demographic_gap`, `combined_gap` | Standardize by age and gender on HiDF or gender on FakeAVCeleb. The combined check also stratifies by base prefix or audio label, retaining both audio versions. The corresponding `_n` is the number of focal clips with support on both sides. |
| `gap05`, `adjusted05`, `fpr05`, `tpr05`, `tpr_eer` | Gaps at a stricter threshold, actual pooled false-alarm and detection rates there, and detection rate at the original EER threshold. The stricter cut excludes all ties at the first score that would exceed 5% false alarms. |

Run `uv run scripts/hidf_face_checks.py --archive <archive>` with the matching HiDF face caches to regenerate [hidf_face_checks.csv](hidf_face_checks.csv). Width is the median detected box width in pixels per clip, summarized by its median across clips. A retry means padding was needed for at least one successful detection. The two checks match exact frame counts or jointly match prefix, quintiles of width and mean detection confidence, and whether a retry occurred. Each uses the Indian group’s weights within shared strata. These are exploratory point estimates.

## Image quality and recording conditions

Run on a worker with authorized originals, matching manifests, face caches and FTCN weights. Omit `--measure` and `--score` to reuse private tables under `DTB_ROOT/quality/`. Only the aggregate CSVs belong here.

```sh
uv run scripts/picture_conditions.py --archive <archive> --measure
uv run scripts/ftcn_quality.py --score
```

[Picture conditions](picture_conditions.csv) reports signed false-positive rate differences as fractions. Each row restricts originals to the indicated square resolution and H.264 before estimating both gaps. The script also prints the one-to-one match of original files across datasets using the twelve measurements, group means and scored counts by overlap. With `--measure`, the script also verifies the pairs against the file sizes and CRC-32 checksums. An independent check on the source ZIP directories matched the same files by CRC-32 and uncompressed byte count.

[FTCN quality](ftcn_quality.csv) reports paired changes in window scores. Positive values mean higher fake scores after editing. `indian_minus_rest` compares those changes between groups. Both tables use [pointwise intervals](../docs/src/content/docs/evaluation.md#image-quality-and-recording-conditions).

## Face characteristics

Run `uv run scripts/picture_conditions.py --archive <archive> --face` to regenerate [face_conditions.csv](face_conditions.csv). With `--measure`, the worker also needs the originals and uniform SCRFD caches or detector weights. The per-video measurements in `DTB_ROOT/quality/face_<dataset>.parquet` remain private. Each `block` selects the [face measures](../docs/src/content/docs/evaluation.md#face-characteristics-and-false-alarms) to balance. Positive `removed` means a smaller signed gap after weighting. [Face measures](face_measures.csv) lists the two unweighted group means per measure and recording format. Where `failed_draws` is positive we withhold adjusted and change intervals. The `effective_rest` column gives the reciprocal sum of squared comparison weights normalized to sum to one.

Run `uv run scripts/ftcn_quality.py --face` to regenerate [ftcn_face.csv](ftcn_face.csv). Add `--score` on a worker to score the same 64 original windows with temporal and masking edits. For `eyes_vs_upper` and `mouth_vs_upper`, the reference score is the upper-band edit. Other rows use the unedited window. The `joint_contrast_*` columns apply to the group difference in score changes.

## Frame timing and alignment stability

Run `uv run scripts/picture_conditions.py --temporal --archive <archive>` for [temporal measures](temporal_measures.csv), [false-alarm gaps](temporal_conditions.csv) and [FTCN false alarms by jitter quintile](ftcn_jitter.csv). Add `--measure` on a worker to rebuild private recording and temporal measurements. The latter use HiDF’s consecutive SCRFD tracks and only transfer to matched FakeAVCeleb interviews. Each `*_rank` is the within-sample probability that a false alarm exceeds a correct rejection on that measure, counting ties as half. Blank ranks mark detectors outside the comparison.

Run `uv run scripts/ftcn_quality.py --temporal` for the [paired temporal controls](ftcn_temporal.csv), then `uv run scripts/ftcn_quality.py --validation` for the [shuffle follow-up](ftcn_shuffle.csv). Add `--score` to each command to regenerate the private scores on a worker. Names containing `_vs_` specify the reference edit. The three `freeze_*` rows compare with the frozen frame, and all other rows compare with the original window. See [methods and interval definitions](../docs/src/content/docs/evaluation.md#frame-timing-and-alignment-stability).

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

## Wild audio

Use the private archive plus the fresh window scores and measurements under `DTB_ROOT`. Only the tables here are public. The 2024 release is evaluation-only. The metadata step uses authorized Hugging Face access to the pinned annotations and file listings and reads the older zip directory by range requests.

```sh
uv run scripts/wild_audio.py --archive "$ARCHIVE" --metadata --all-models --acoustics
```

- [Partial replacement](audio_dilution.csv) uses the fresh DF Arena 1B In-the-Wild windows. A scored clip with one window contributes one value. The harness tiles clips shorter than a window and excludes clips under one second. After sorting by item ID, independently permute each speaker’s real and fake clips without replacement. Use as many complete groups of eight per class as both classes permit. Replace the first k genuine scores with the corresponding fake scores. The unmodified genuine sequences set the cutoffs. Seed 20261230 gives the counts. Min, median and max summarize the rates over seeds 0 through 99, reusing the source pool. These are sensitivity checks, not independent replications.
- [Matched length](audio_length.csv) weights classes separately, giving each count from two through six windows equal mass. [File and annotation characteristics](audio_conditions.csv) bound the file data rate using total bytes and the possible duration for n windows, from max(1, (n − 1) × 4.0375) to n × 4.0375 seconds. The four annotation columns count nonblank comments, mentions of lip sync, mentions of audio, voice, speech or dubbed, and membership of the authors’ test split. The latter is a metadata field. The manual evidence check sampled 50 fake clips per group in item ID order using pandas sample with random state 20261230, concatenated misses then catches and shuffled with random state 427. A single AI reviewer read the public comments with links masked and detector outcomes hidden. Only explicit statements of altered or fabricated sound counted. This checks written support, without re-authenticating the recordings.
- [Transfer](audio_transfer.csv) compares each collection at its own 5% false-positive limit and then holds each older equal-error cutoff fixed. [Votes](audio_votes.csv) count simultaneous positives at the 5% limits. A score must exceed the (floor(0.05 × genuine count) + 1)th highest genuine score, so ties at the boundary stay negative. Taking 5% per detector does not give a combined 5% budget.

For fresh per-window diagnostics, run the following on an authorized worker with verified weights and originals. Use the same clean code revision for all parts. Keep the resulting `quality/wild_audio/` tree private. The scripts leave primary benchmark scores untouched.

```sh
for ev in in_the_wild deepfake_eval_2024_audio; do
  uv run scripts/wild_windows.py --evalset "$ev" --model df_arena_1b
  uv run --with webrtcvad-wheels==2.0.14 scripts/wild_windows.py --evalset "$ev" --measure
done
```

Repeat the scoring command for each of the eleven models before running the analysis above. Omit `--all-models` for DF Arena 1B alone. The acoustic check uses 30 ms frames of the shared 16 kHz mono waveform. WebRTC VAD mode 2 estimates speech activity. Quiet frames have RMS at or below −60 dBFS. Median non-quiet, non-speech level is only a background proxy. The 95% spectral roll-off measures where cumulative power reaches 95% after resampling. The source sampling rate and reported stream bitrate come from the original container.

[Acoustic summaries](audio_acoustics.csv) report per-clip medians and quartiles with nonmissing counts. [Codecs](audio_codecs.csv) use decoder names. [Matched comparisons](audio_matched.csv) contrast newer fakes missed by all eleven with those caught by at least one. Within each codec and window count, minimize the sum of absolute duration differences without replacement using linear assignment. Match separately for each measure after excluding missing values. Differences are means of paired differences, shared miss minus detected fake. Percentile intervals use 10,000 pair resamples and 99% marginal coverage for five comparisons (Bonferroni). Matching is held fixed. Clips can share sources, which these intervals cannot account for.

[Pooling](audio_pooling.csv) reports results at the empirical 5% boundary for each rule. The columns `real_at_one` and `fake_at_one` count scores tied at the ceiling. The top-two rule keeps the single score for one-window clips. Gained and lost count switches relative to the mean among fake clips. Only DF Arena 1B on Deepfake-Eval-2024 has paired percentile intervals for the change in detection (2,000 draws stratified by class, seed 20261230). [Length check](audio_pooling_length.csv) uses the same overall cutoffs, then refits within each length group. Recovered counts refer to the 352 fakes missed by all eleven using the original means.

## Transferring audio cutoffs

Run `uv run scripts/audio_transfer.py --archive <archive>` with the private archive and the SEA-Spoof, IndicSUPERB, IndicSynth (all twelve languages) and Urdu CSALT manifests. The script reads scores only. For the two releases with embedded audio, it also accepts metadata projections in `DTB_ROOT/quality/audio_transfer/{sea_spoof,indicsynth}.parquet`. Use the pinned revisions and the builders' original shard and row numbers. Keep the item key, label, language, split and speaker, plus method and source speaker for IndicSynth. SEA-Spoof only needs validation and evaluation rows. For IndicSynth apply the builder's `mark_sample` to the metadata before selecting the sample. The [protocol](../docs/src/content/docs/evaluation.md#transferring-audio-cutoffs) explains the partitions and resampling.

| File | How to read it |
| --- | --- |
| [audio_cutoff_transfer.csv](audio_cutoff_transfer.csv) | One cell per detector, calibration source, evaluation target and budget in percent. Rates are fractions. Flag strictly above `cutoff`. `cal_fp`, `fp` and `tp` count flags among `cal_n`, `real_n` and `fake_n` scored clips. Each `_failed` count is additional. `_lo` and `_hi` are pointwise 95% limits. Retain both contamination verdicts. |
| [audio_partitions.csv](audio_partitions.csv) | Counts before scoring failures, distinct known target speakers or voices, clips without IDs and removals for potential speaker overlap. |
| [audio_runs.csv](audio_runs.csv) | Join by detector and evalset for each side. `published` links to the original pooled summary by run ID. `archive` identifies the score record used. Six Hindi IndicSynth records predate descriptive model changes and pass the same compatibility and metric checks. |

The separate `--private-bangla` run also needs the BanglaFake manifest. It writes only under `DTB_ROOT/quality/audio_transfer/`. Keep its outputs private under the [data policy](../docs/src/content/docs/data_policy.md#licence-clauses-that-bind-us).

## Combining audio detectors

Run `uv run scripts/audio_combinations.py --archive <archive>` with the same SEA-Spoof runs as the cutoff transfer study. The archived keys identify the release split. Supply the SEA-Spoof manifest or `DTB_ROOT/quality/audio_transfer/sea_spoof_evaluation.parquet`, a metadata projection of the pinned evaluation shards with the builder's item keys, label, language, split, subject ID and method (source_model). The [protocol](../docs/src/content/docs/evaluation.md#combining-audio-detectors) covers selection, calibration, failures and paired uncertainty. Rates and differences are fractions. Budgets are percentages.

| Table | Contents |
| --- | --- |
| [Selection](audio_combination_selection.csv) | All eleven development candidates per language and budget, ranked by detections. Includes development cutoffs, counts, normalization, contamination verdict and mean inference milliseconds per scored clip from the published run. |
| [Rules](audio_combination_rules.csv) | One row per frozen rule. Counts and exclusions by stage, validation cutoff and false alarms, evaluation rates, recovered and newly missed fakes, signed changes from the single detector and paired 95% limits. Extra inference time sums the two additional members' means. |
| [Generators](audio_combination_generators.csv) | Evaluation fake counts, exclusions, detections, rates and both directions of disagreement by release source_model. Keep separate labels when the release distinguishes source corpora. |

## Simulated sharing

[Sharing aggregates](sharing.json) come from [the paired pilot](../docs/src/content/docs/results.md#simulated-sharing). Only run on an authorized research worker with room for both datasets. Use the benchmark commit in the report, the locked environment and a private `DTB_ROOT`.

```sh
uv sync --frozen
uv run scripts/setup_datasets.py urdu_csalt hidf --manifest
uv run scripts/setup_models.py aasist xception
uv run scripts/sharing.py
```

The script checks parity, locked weights and the two clean evalsets. It writes calibration and variant scores under `DTB_ROOT/quality/sharing/` in a fresh directory per evaluation. Temporary media disappear after each recording. Only the contents of `aggregate.json` belong in the report's `results` array. The [SPARK stage](../docs/src/content/docs/spark.md) adds the code revision. These are controlled subsets, separate from full benchmark runs.

| Field | Meaning |
| --- | --- |
| `group` | Genuine clips, all fakes or one of two Urdu generators. Generator rows overlap the fake total. HiDF gives neither language nor generator per clip. |
| `reference`, `condition` | Ordered pair of versions. Compare against the original, the one-pass control or, for the second pass, the first compressed copy. |
| `n`, `sources`, `paired` | All originals, distinct speakers or base videos, and clips scored in both versions. |
| `before_positive`, `after_positive` | Flagged as fake among complete pairs. Divide by `paired` for false-alarm rates on real clips or detection rates on fakes. |
| `to_real`, `to_fake`, `flip` | Opposite directions of change. Their sum divided by `paired` is the flip rate. |
| `failed_before`, `failed_after`, `new_failures`, `recovered` | Failures among all `n` originals, including unchanged failures in both totals. |
| `positive_change`, `failure_change` | After minus before, divided by `paired` and `n` respectively. Each rate or change is a triple of estimate and lower and upper 95% limits, in fractions. A missing denominator gives null. |

Selection orders source IDs and then recording IDs within each stratum by SHA-256 of UTF-8 `sharing-v1:` followed by the ID. The first five Urdu speakers contribute 40 genuine clips each for calibration. Each remaining speaker contributes ten real, five VITS and five Tacotron recordings. The first 40 Indian-labelled HiDF bases supply genuine calibration videos. Each remaining base contributes a real video and its face swap. IDs and split assignments stay private.

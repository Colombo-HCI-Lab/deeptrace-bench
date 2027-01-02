# deeptrace-bench

How well do deepfake detectors work on South Asian faces and voices? We test published models without retraining and compare their scores across datasets, languages, generators and demographic groups where labels are available. We start with existing datasets and plan to evaluate submissions collected through [deeptrace](https://github.com/Colombo-HCI-Lab/deeptrace).

[Read the findings](https://colombo-hci-lab.github.io/deeptrace-bench/results/#findings) · [Compare speech detectors](https://colombo-hci-lab.github.io/deeptrace-bench/results/#grid-speech) · [Compare face and audio-visual detectors](https://colombo-hci-lab.github.io/deeptrace-bench/results/#grid-faces) · [Follow the timeline](https://colombo-hci-lab.github.io/deeptrace-bench/)

## Reading a result

Start with one test set and compare detectors down its column. Select a score to see its uncertainty, sample size and warnings. AUC describes how well a detector ranks clips. To see how many fakes it catches under a false-alarm limit, look at the detection rate at 5% FPR. The [evaluation rules](https://colombo-hci-lab.github.io/deeptrace-bench/evaluation/#metrics) explain how we choose the threshold.

Follow the link in the score details to the published summary. The [results guide](results/README.md) explains the group tables in the same folder. Check the [limits of the comparison](https://colombo-hci-lab.github.io/deeptrace-bench/results/#read-this-first) before citing a score.

## Docs

The [benchmark site](https://colombo-hci-lab.github.io/deeptrace-bench/) is built from [these Markdown files](docs/src/content/docs).

| To | Read |
| --- | --- |
| understand the pipeline and the terms | [How it works](https://colombo-hci-lab.github.io/deeptrace-bench/method/) |
| install it and run the smoke test | [Getting started](https://colombo-hci-lab.github.io/deeptrace-bench/getting_started/) |
| check a model or a dataset | [Models](https://colombo-hci-lab.github.io/deeptrace-bench/model-catalog/), [Datasets](https://colombo-hci-lab.github.io/deeptrace-bench/dataset-catalog/) |
| see how a number is made | [Evaluation](https://colombo-hci-lab.github.io/deeptrace-bench/evaluation/) |
| run on a GPU | [Where to run](https://colombo-hci-lab.github.io/deeptrace-bench/spark/) |
| add a model or a dataset | [Adding a model](https://colombo-hci-lab.github.io/deeptrace-bench/adding_a_model/), [Adding a dataset](https://colombo-hci-lab.github.io/deeptrace-bench/adding_a_dataset/) |

## Data stays out of git

Datasets, weights, manifests and per-item scores live under `DTB_ROOT`, never in the repo, and the pre-commit hook enforces it ([Data policy](https://colombo-hci-lab.github.io/deeptrace-bench/data_policy/)).

### Checking a private E7 sample

The [E7 protocol](https://colombo-hci-lab.github.io/deeptrace-bench/evaluation/#south-asian-recordings-in-circulation) covers permissions, independent track reviews, adjudication, source checks and selection bias. The [metadata audit](scripts/audit_deeptrace.py) can flag gaps before review. The [report script](scripts/report_deeptrace.py) assumes those decisions are complete. Neither script establishes permission or authenticity.

For each approved comparison, place a task-specific `cohort.parquet` and `plan.json` together under `DTB_ROOT/e7/FREEZE/`. Use a new freeze name for every revision. Keep the review evidence, original decisions, partial spans, exclusions and matching rationale private alongside the plan.

| Cohort fields | What to supply |
| --- | --- |
| `item_id`, `file_hash_sha256`, `split` | One row per distinct clip with its lowercase digest. Use genuine `val` recordings for calibration and matched `test` recordings for evaluation. |
| `label_audio`, `label_video` | Adjudicated `real` or `fake` for each track the task uses. Joint evaluation needs both and counts either fake track as positive. |
| `source_group`, `subject_id` | Reviewed source and identity codes. This analysis requires both. Report exclusions for unknown identities separately. Include known `source_subject_id`, `pair_id`, `near_duplicate_group`, `found_url` and `original_source_url` links so the script can check for indirect overlap. |
| `language`, `method_family`, `control_id` | Use one verified language code, `mul` for mixed speech, `und` or blank for unknown and `zxx` for no speech. Preserve individual mixed-language codes in the review record. Give each fake a task-specific manipulation category and the ID of one matched genuine test clip in the same language category. A match alone does not imply a shared source. |

In the plan, set `task` to `audio`, `video` or `joint`, `cohort_sha256` to the digest of the Parquet file and `runs` to the list of expected benchmark run IDs. Freeze the detector configurations, weights and processing choices before scoring.

1. Run `uv run scripts/report_deeptrace.py FREEZE` before scoring. Inspect `coverage.json` for sample sizes, independent groups and reused controls. Resolve any source or identity crossing between splits.
2. After authorized scoring, run `uv run scripts/report_deeptrace.py FREEZE --run RUN_ID`. Each run must cover the entire cohort exactly once, including failures. The script checks the run record against its ID and writes `RUN_ID.json` beside the plan. Verify the scored files against the frozen inventory separately.
3. Review the private reports. Each comparison counts distinct controls once. The script requires at least 30 connected groups in calibration and each test class after failures to show rates. It recalibrates the strict 5% cutoff in each of 2,000 group bootstrap draws. An undefined draw leaves the interval unset. Only vetted, non-identifying aggregates may leave the store.

## Licence

Not yet chosen. The repo has been public since 2026-10-05, so GitHub Pages can serve the site. Upstream detector code keeps its own licence and is never copied in unless it is MIT.

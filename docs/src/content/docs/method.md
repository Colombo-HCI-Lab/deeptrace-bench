---
title: "How it works"
description: "From a published detector to one trusted number: the pipeline, the checks along it, the terms every doc uses, and the repo's layout"
---

We test open deepfake detectors on South Asian audio and video using their published weights, without retraining. We check our implementation against the original code and screen for overlap with training data.

## In plain words

**Can a detector rank real and fake clips?** AUC measures how often a randomly chosen fake gets a higher fake score than a real clip. A score of 0.5 means chance. Below 0.5, the detector more often ranks the real clip higher. [How to read the scores](results.md#reading-the-numbers)

**How many fakes would we catch with few false alarms?** For each detector and test set, we find the threshold that catches the most fakes while flagging at most 5% of real clips. A detector can rank clips well overall and still miss many fakes at that threshold. [See the international audio comparison](results.md#audio-in-the-wild-on-deepfake-eval-2024)

**Who gets flagged by mistake?** For HiDF we use one threshold per detector and compare the share of real examples it labels fake in each group. Small groups make these estimates less precise. [See the breakdown](results.md#video-hidf)

We also report results by language, generator and gender where labels are available. Three checks in the pipeline below determine which results count. Datasets, weights and individual scores stay outside Git under the [data policy](data_policy.md).

## The pipeline

| Step | Script | What it does | Writes, under `DTB_ROOT` |
| --- | --- | --- | --- |
| Configure | `configs/` | One YAML per model (upstream commit, weights, training data), dataset (access, licence, provenance) and evalset, plus the face detector and the one evaluation setup | nothing; configs live in git |
| Set up | `setup_models.py`, `setup_datasets.py` | Fetches pinned upstream code and hash-checked weights. Fetches a dataset, links a copy obtained by request (`--from`) or samples a few items (`--sample N`), then writes its manifest | `weights/`, `upstream/`, `datasets/`, `manifests/` |
| Score | `score.py` | Runs the contamination guard, then shared preprocessing (4 s audio windows; detected, aligned face crops, cached) and one P(fake) per item. Sharded; resumes after a kill | `faces/`, `scores/` |
| Evaluate | `evaluate.py` | AUC and EER with 95% intervals on scored items, overall and per group. Report failures separately | `results/` |
| Publish | `evaluate.py --publish` | Copies the aggregate tables into the repo | the repo's `results/` |

| Other script | Use |
| --- | --- |
| `smoke.py` | the whole pipeline on a few items, with a readable report ([Getting started](getting_started.md)) |
| `parity.py` | checks an adapter against upstream code ([Adding a model](adding_a_model.md#5-before-any-result-counts)) |
| `shortcut.py` | the [shortcut probe](evaluation.md#shortcut-probe): can trivial sound or picture features alone tell an evalset's real clips from its fakes |
| `profile_models.py` | parameters, FLOPs, GPU time and memory per model, into `results/profile/` |
| `build_site.py` | rewrites the site's data from the store; commit what it writes, and a push to `main` redeploys |
| `archive.py` | copies per-item results and run records into the project's private archive ([The store](store_layout.md#archive)) |

The store's full tree is in [The store](store_layout.md).

## The checks

| Check | What it stops |
| --- | --- |
| Parity | an adapter that scores differently from the authors' code, so a weak number means a weak model and not a bug of ours: it must agree within 1e-3 on about 200 items |
| Contamination guard | a model scored on a dataset it trained on. It compares datasets, not the generators behind them ([verdicts](evaluation.md#contamination-verdicts)) |
| Publish guard | pipeline tests, smoke runs and per-item data reaching the repo: `evaluate.py --publish` refuses them |

## Key terms

### What gets scored

| Term | Meaning |
| --- | --- |
| Dataset | a published corpus, configured once in `configs/datasets/` |
| Evalset | the exact slice that gets scored: which datasets, which items, which labels, how real and fake pair up. Everything is scored through evalsets |
| Pair | one model scored on one evalset: the unit of a run, a result and a cell of the results grid |
| Quick share (quick subset) | a fixed, smaller sample of an evalset, capped per group, so slow models finish in a day. Its id carries `_quick`; compare quick runs with each other, not with full-set runs ([Quick subsets](evaluation.md#quick-subsets)) |
| Manifest | one table per dataset, one row per item: label, generator, speaker or face, group attributes |
| Same corpus | real and fake items share recordings or speakers. Only these give headline numbers |
| Cross corpus | real and fake come from different corpora, so recording differences can give the label away. Never in headline numbers |
| Zero-shot | released weights scored on data outside their training, with no fine-tuning |
| P(fake) | a score from 0 to 1, averaged over windows or frames. A score of 0.8 need not mean an 80% chance of a fake |
| False-positive rate | the share of scored real items flagged as fake. Group comparisons use the same threshold across all groups for a detector on a test set |
| Pipeline test | a dataset or evalset that only proves the code runs; never reported |
| Smoke namespace | `DTB_ROOT/smoke/`, where samples and smoke runs live apart from real ones |

### Why a number counts

| Term | Meaning |
| --- | --- |
| Adapter | the wrapper that runs a detector's upstream code in this repo's one environment |
| Parity | the adapter scores the same items as the authors' code; the first of the checks above |
| Reproduction | a detector scored on its own paper's test set and compared with the published number |
| Score direction | settled once a reproduction lands above chance, its whole 95% interval included, so a high score really means fake |
| Contamination guard | refuses to score a model on data it trained on; the second check |
| Provisional | a run whose model lacks a parity check or a settled score direction |
| Publish guard | keeps pipeline tests, the smoke namespace and per-item tables out of the repo; the third check |
| Wave | a list of pairs scored together as one SPARK job (a `waves/<name>.yaml` file; [Many pairs at once](spark.md#many-pairs-at-once-waves)). A model's `wave:` config number is the order models were brought in |
| Decision 4, decision 5 | choices the team hasn't settled yet ([Timeline](progress.md#next)) |

## The repo

| Folder | Holds |
| --- | --- |
| `configs/` | one YAML per model, dataset, evalset and tool; `eval/default.yaml`, the one evaluation setup; `corpora.yaml`, corpora seen only in training; `weights.lock.yaml`, every weight's hash |
| `src/deeptrace_bench/` | the harness: config registry, dataset builders, preprocessing, adapters, scoring, metrics and the guards |
| `scripts/` | the commands above, the pre-commit hook and the upstream-side parity scorers |
| `results/` | published aggregates, parity summaries, compute profiles. No per-item data |
| `patches/` | fixes for pinned upstream code, which is cloned into the git-ignored `third_party/` |
| `slurm/` | the same steps as job templates for Curnagl |
| `docs/` | this site |
| `tests/` | unit tests on synthetic fixtures |
| `DTB_ROOT`, outside git | datasets, weights, manifests, per-item scores ([Data policy](data_policy.md)) |

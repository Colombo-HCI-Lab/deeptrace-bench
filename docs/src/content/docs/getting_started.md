---
title: "Getting started"
description: "Install the harness, run the smoke test, and read its report"
---

## What you need

[uv](https://docs.astral.sh/uv/), and a machine the harness runs on: an Apple Silicon Mac for the tests and the smoke test, Linux x86_64 with an NVIDIA GPU for everything. [Where to run](spark.md) lists every machine; the team's GPU cluster needs none of this setup. Terms such as evalset and parity are defined in [How it works](method.md#key-terms).

## Install

```bash
git clone https://github.com/Colombo-HCI-Lab/deeptrace-bench.git && cd deeptrace-bench
git config core.hooksPath scripts/hooks   # refuse commits that contain data
cp .env.example .env                      # set DTB_ROOT outside the repo and edit or remove HF_HOME
uv sync --frozen                          # Python 3.12, torch 2.8 (CUDA 12.8 wheels on Linux)
uv run pytest
```

## First run: the smoke test

```bash
uv run scripts/smoke.py --model aasist --evalsets urdu_csalt   # two real and two fake Urdu clips
```

Open `$DTB_ROOT/smoke/reports/latest.md` and check the verdict. A **PASS** means the [pipeline](method.md#the-pipeline) ran end to end. Four clips are too few to judge a detector. On **FAIL**, follow the log link in the report to the failed step.

For video and images, run the default smoke test. The first run downloads GenD, its CLIP backbone and the face detector (about 3 GB).

```bash
uv run scripts/smoke.py
```

Both commands fetch and verify the pinned weights automatically. Samples, scores and reports stay under `$DTB_ROOT/smoke/`. Run the smoke test after a pipeline change and before a full run with a new model or dataset.

| Flag | Default | Effect |
| --- | --- | --- |
| `--model` | `gend` | the model to test |
| `--sample N` | 2 | N real and N fake items per dataset |
| `--evalsets` | compatible pipeline tests, one per dataset | choose specific compatible evalsets, still in the smoke namespace |
| `--device` | `auto` (cuda, then mps, then cpu) | force a device |
| `--keep` | off | keep earlier smoke faces and scores, which are otherwise deleted so a fixed bug can't pass on stale ones |

`setup_models.py --list` and `setup_datasets.py --list` print every model and dataset with its status.

## Get the datasets

Each dataset's page under [Datasets](catalog.md#datasets) says how to get it: the command for an open one, the form or email for one on request. Anything already in the store is skipped.

```bash
uv run scripts/setup_datasets.py urdu_csalt banglafake --manifest        # open: download, then build the manifest
uv run scripts/setup_datasets.py indicsynth --languages hi bn ur         # only some of its languages
uv run scripts/setup_datasets.py fakeavceleb --from /path/to/copy        # on request: link in the copy you were sent
uv run scripts/setup_datasets.py urdu_csalt --sample 2 --manifest        # a few items first, in the smoke namespace
```

## The pipeline-test datasets

Without `--evalsets`, AASIST reads the audio track of `unidatapro_av`. The first example selects Urdu CSALT explicitly. GenD runs `unidatapro_videos` and the image set. Models that need consecutive frames, such as LipForensics, skip images.

| Evalset | Modality | Items | Exercises | Source, licence |
| --- | --- | --- | --- | --- |
| `mendeley_roop_akool` | image | face-crop frames, Bangladeshi and Indian subjects | the image path, the padded detection retry, remote-zip sampling | [Mendeley Data](https://data.mendeley.com/datasets/pdcp9mjy3z/3), one 4.1 GB zip; CC BY 4.0 |
| `unidatapro_videos` | video | 5 real phone videos, 5 face-swap fakes made from them | video decoding, frame sampling, frame-score averaging, Hugging Face sampling | [Hugging Face](https://huggingface.co/datasets/UniDataPro/deepfake-videos-dataset); CC BY-NC-ND 4.0 |
| `unidatapro_av` | audio-video | the same ten videos, with sound | the audio-visual path | as above |

## Reading the report

`$DTB_ROOT/smoke/reports/latest.md` is a copy of the newest report (a copy, not a link, so a store shared between machines can always replace it).

| Part | Shows |
| --- | --- |
| Verdict | PASS or FAIL, with reasons |
| Provenance | repo commit and whether the tree was dirty, sample size and seed, upstream commit, weight and face-detector hashes, library versions, a link to the full log |
| One table per evalset | label, method, score and status for each item. For visual models, also check the frame counts and crop thumbnails |

For image and video runs, inspect the crops. Faces should be centred and upright with level eyes, with black edges only where the 1.3 margin runs past the frame. An off-centre, rotated or mostly-background crop means detection or alignment broke, whatever the scores say.

It passes when every step exits 0, every item has a score row with a known status (`ok`, `no_face`, `unreadable`, `too_short`, `empty_audio`, `no_audio`), each evalset has at least one `ok` item, and every score is in [0, 1]. With four items, AUC and EER are noise.

## Checks worth repeating by hand

| Command | Expect |
| --- | --- |
| `uv run scripts/smoke.py --device cpu`, after an MPS or CUDA run | scores agree to about 1e-3 (GenD agrees to 2e-6 between MPS and CPU) |
| `uv run scripts/score.py --model gend --evalset urdu_csalt` | exit 2 (a video model can't score audio), no run folder created |
| `uv run scripts/evaluate.py --smoke --model gend --evalset unidatapro_videos --publish` | exit 2 |

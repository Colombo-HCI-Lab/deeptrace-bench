---
title: "Evaluation"
description: "How a score becomes a number: evalsets, preprocessing, the settings still open, metrics, contamination verdicts and the shortcut probe"
---

Every setting lives in [`configs/eval/default.yaml`](/configs/eval/default.yaml), still `proposed` until the team settles [decision 5](progress.md#next). A changed setting changes every run id ([naming rules](store_layout.md#naming-rules)), so results from different settings never mix. Terms such as evalset, parity and score direction are defined in [How it works](method.md#key-terms).

## Evalsets, not datasets

An evalset (`configs/evalsets/<id>.yaml`) combines one or more datasets, a filter, optionally a forced label, and a pairing:

| Pairing | Real and fake come from | Examples | In headline numbers |
| --- | --- | --- | --- |
| `same_corpus` | the same recordings or speakers | Urdu CSALT, BanglaFake, FakeAVCeleb, IndicSynth with its source IndicSUPERB | yes; speech sets with their [shortcut probe](#shortcut-probe) score beside them |
| `cross_corpus` | different corpora, so microphone, noise, loudness or sample rate can give the label away | MLAAD fakes with real speech from elsewhere | never; each gets a [shortcut probe](#shortcut-probe) |

Models that read voice and face together score audio-visual evalsets, where a clip is fake if either track is. A video evalset marked `voice_untouched` is open to them too: its clips have sound and its fakes keep the original voice, so both labels agree. HiDF is the only one so far.

### Quick subsets

An evalset may score a fixed share of its items through a `subset` block: `per_stratum` items from each group of the `strata` columns, so small groups stay whole and large ones are capped. Which items are kept depends only on the seed and the item ids, so every machine scores the same ones, and a larger `per_stratum` keeps every item of a smaller one. The block is part of the evalset's config, so a subset run never shares a run id with a full one.

A quick subset (also called a quick share) is a smaller sample of an evalset, for slow models. Quick evalsets carry `_quick` in their id. `hidf_video_quick` (2,011 of 8,722 items, up to 250 per label and race) and `mavos_dd_hi_video_quick` (up to 300 videos per method) exist so every video model finishes within a day. Because the caps even out the groups, their overall numbers weigh races or generators more evenly than the full sets do; compare them with each other, not with full-set runs.

## Preprocessing

| Input | Preprocessing | Item score | Failure status |
| --- | --- | --- | --- |
| Audio | 16 kHz mono, 64,600-sample windows (about 4 s); a clip shorter than a window is tiled up to one, as AASIST does | mean of window scores | `too_short` under 1 s |
| Video, images | one shared face detector (insightface's SCRFD-10GF, `det_10g.onnx`) on 32 evenly spaced frames, keeping the largest face per frame and caching its box and five landmarks; an image is a one-frame video. Each model then cuts its own crop from the cache | mean of frame scores | `no_face`: fewer than 8 frames with a face (video), or none (image) |
| Frame-run models (HAVIC, LipForensics and the other clip and audio-visual models) | their own frame sampling and detection cache, each described in [Models](models.md#per-model) | per model | as for video |

Each model crops the cached faces its own way (size, margin and alignment from its config), because detectors do worse on crops unlike the ones they trained on. Code: `preprocess/faces.py`, `preprocess/scrfd.py`.

| `input.crop.align` | Crop | Used by |
| --- | --- | --- |
| `five_point` | landmark alignment | GenD, the DeepfakeBench detectors, Effort |
| `none` | a square around the box | no model yet |
| `box` | the box widened per side and stretched | SBI's test crop, HAVIC's raw box |

- **Tight face crops.** The detector needs some context around a face, so datasets of ready-made face crops defeat it. A frame or image with no face is retried once with a black border (`image_pad_retry`, `video_pad_retry`). On HiDF's 512 px face-crop videos this took detection from 6 of 32 frames to 32 of 32 on half the sampled videos. The cache records which frames needed it.
- **Native mode.** Reproducing a paper with the model's own preprocessing (`score.py --preprocessing native`) gets a different run id. Not built for video and image models; `score.py` refuses it.

## Settings still open

Decision 5 settles these:

| Setting | Ours now | Alternative |
| --- | --- | --- |
| Audio clip score | the mean over every 4 s window, refusing clips under 1 s | the first 4 s only, or the whole utterance, as some upstreams do ([Models](models.md#per-model)) |
| Face detection threshold | 0.4, `detector.py`'s default | 0.1, as GenD's README preprocesses FF++ |
| Frame sampling | 32 evenly spaced frames | `detector.py`'s "at least 32 frames with a face, spreading out from the middle" |
| Crop size | each model's config; `size: null` keeps native size (GenD, HAVIC) | one rule for every model |
| Padding retry for tight crops | on | off |
| Video decoding | OpenCV, which applies the rotation stored in phone videos | PyAV, used by GenD's preprocessing, which doesn't. Settle at parity time; decoding is one function, `read_video_frames` |

## Metrics

| Metric | How |
| --- | --- |
| AUC and EER | fake as positive, overall and per group, each with a 95% stratified bootstrap interval (1,000 resamples) |
| Per-group FPR and FNR | at one global threshold, the overall EER point; they catch a group that ranks well but is miscalibrated, which an AUC gap misses |
| Fake detection rate at 1% and 5% FPR | overall and per group (`tpr_at_fpr01`, `tpr_at_fpr05`): the share of fakes caught at the best threshold that wrongly flags no more than 1% or 5% of real items; 5% is `metrics.fixed_fpr_reference` |
| Accuracy and balanced accuracy | at the overall EER threshold; balanced accuracy averages the real and fake hit rates, so a mostly real set can't flatter a model that calls everything real |
| Average precision | the area under the precision-recall curve, fake as positive |
| Compute | every summary's `compute` block: time per phase, load and inference ms per item (mean, p50, p95), items and inputs per second, how much faster than real time for audio, peak GPU and process memory, mean GPU utilisation and power, and energy from the GPU's counter, with the GPU, driver, CUDA and torch versions. Recorded per scoring session in the run's `telemetry/` folder (`deeptrace_bench.telemetry`) |
| Failures | Total and per-group counts include clips that could not be scored. AUC, EER and error rates use only scored clips. Compare failure rates across groups because unequal coverage can bias comparisons. |
| Small groups | Groups with fewer than 30 real or 30 fake items are flagged. The gap calculation requires at least 30 scored items of each class. |
| Group gap | highest group FPR minus the pooled FPR for all other eligible groups, at the same overall EER threshold |

**How to read the [false-alarm gaps](/results/group_gaps.csv).** Each detector gets one threshold per evalset. For each available attribute (race, ethnicity, age, gender or language), compare the group with the highest false-positive rate against all other eligible groups combined. Divide the other groups’ total false positives by their total number of scored real clips. This gives each clip equal weight. Multiply the CSV’s `gap` by 100 for percentage points.

- Both sides exclude missing labels and groups with fewer than 30 successfully scored real or 30 successfully scored fake clips. With fewer than two eligible groups there is no comparison. Each group tied for the highest rate gets its own row against the remaining groups.
- [GenD on HiDF](results.md#video-hidf) flags 25 of 90 real clips in the Indian group and 478 of 4,271 in the rest. The gap is 27.8% minus 11.2%, or **16.6 percentage points**.
- The gap describes these clips at this threshold. Selecting the highest rate can exaggerate differences, especially in small groups. Repeated clips of the same person can also make a group look more precisely measured than it is. Check group sizes, failures and the detector’s overall performance before interpreting a gap. A detector that flags every clip has a gap of zero.

Decision 4 (proposed, `reporting.attribute_rule`): an attribute becomes a required field of the data dictionary if both models in a modality shift by 5 or more AUC points across its values. It is recorded before results arrive so it can't be fitted to them.

### Transferring audio cutoffs

The [transfer test](results.md#do-audio-cutoffs-travel) asks how a fixed threshold behaves on new recordings. For each frozen detector, sort the scored genuine calibration clips from highest to lowest score. For a budget of *p* percent and *n* scores, take the score at position ⌊*np* / 100⌋ + 1, counting from one. Flag only scores **strictly above** it. This keeps every tie at the boundary together and can leave some budget unused. Even with no ties, the limit applies only to the calibration sample. Freeze that cutoff for all targets, including the source's own held-out clips.

| Collection | Genuine calibration speech | Evaluation speech |
| --- | --- | --- |
| SEA-Spoof | Official validation split | Official evaluation split. Omit training clips and validation fakes. |
| IndicSynth | Kathbath `test` speakers | Kathbath `test_known` speakers and the benchmark’s sampled fakes. Remove calibration IDs found among any evaluation speakers, including source and target voices across all twelve languages. |
| Urdu CSALT | Eight of 17 speakers | The remaining nine, including their imitations. Shuffle sorted speaker IDs once with NumPy’s default generator and seed 0. |

The [partition audit](/results/audio_partitions.csv) counts clips before failures. We excluded 416 genuine calibration recordings because their speaker IDs also occurred in evaluation data across the twelve IndicSynth languages (157 Hindi, 224 Punjabi, 35 Sanskrit). An ID match across languages need not indicate the same person. No clip key occurs on both sides. IDs are local to each collection. Different keys cannot rule out duplicate recordings or a shared speaker across collections. SEA-Spoof lacks IDs on all genuine clips and most fakes, so we cannot establish speaker independence there. BanglaFake’s SUST recordings lack speaker IDs and its news subset lacks fakes. Only five Mozilla speakers support a split, two for calibration and three for evaluation. Four detectors had compatible archived scores for this check. Four others used different evaluation settings and three lacked archived scores. We withhold the results under the [data policy](data_policy.md#licence-clauses-that-bind-us).

For each detector we checked the model configuration, weight hashes, upstream revision, preprocessing and evaluation settings. We recomputed pooled AUC, EER, detection at both budgets and class and failure counts from the [archived runs](/results/audio_runs.csv) before partitioning. The original grid stays pooled. Failed clips count separately at each step and never enter the rate denominators.

Each interval covers one rate. In each of 2,000 bootstrap draws (seed 0), resample calibration speakers with replacement, keep all their scored clips and estimate both cutoffs again. Resample evaluation speakers independently within each class and apply every source’s cutoffs to the same target draw. For fakes, group by target voice. Treat each clip without an ID as a separate unit. Report the 2.5th and 97.5th percentiles. Repeated unlabelled speakers and shared conversion sources can make these intervals too narrow. With few speakers or no observed errors, even a narrow interval can be misleading. The intervals do not adjust for comparing many cells.

### Combining audio detectors

We compare three rules on SEA-Spoof alone. Run the comparison separately in Hindi and Tamil at each false-positive budget (1% and 5%). Use the [verified archived scores](/results/audio_runs.csv) from the eleven frozen detectors. Require all eleven scores for a clip at every stage and count exclusions. A failed prediction never counts as a negative.

1. **Select on the training split.** Treat these scores as development data. Rank each detector by the fraction of development fakes caught at the budget on genuine development clips. Break ties by detector ID in ascending order. Take the first as the single baseline and the first three as the combination members. Standardize each member's score by subtracting its genuine development mean and dividing by its genuine development standard deviation (population denominator).
2. **Calibrate on genuine validation clips.** Use the baseline's raw score, the median standardized score (at least two of three votes above a common threshold), or the arithmetic mean of the three standardized scores. For each complete rule separately, flag strictly above the (floor(budget × genuine count) + 1)th highest score. Ties stay negative. Use the same cutoff convention for development ranking. Ignore validation fakes.
3. **Freeze and compare on the evaluation split.** Count genuine flags and fake detections, including fakes gained and lost against the baseline. Keep one cutoff across generators. The budget constrains calibration only. For pointwise 95% intervals on rate differences, draw 2,000 paired bootstrap samples per language and class (seed 0), keeping the same clips for every rule. Resample labelled voices as clusters and each clip without a voice ID separately. The intervals condition on the selected rules and cutoffs and omit selection and calibration uncertainty. Missing speaker IDs can make them too narrow. Treat generator counts as descriptive.

The release splits separate item keys. We cannot rule out repeated speakers or duplicate recordings. Eight detectors have possible Common Voice overlap through pretraining. Earlier analyses examined pooled and split results, so this comparison is exploratory. No detector weights change.

### Uncertainty in false-alarm gaps

For a comparison across detectors, use the **joint 95% interval** where available. It accounts for looking across both groups and detectors on the same clips. An interval that includes zero leaves the direction uncertain. A positive lower limit supports a higher rate for that group than for the rest pooled. It does not establish that this group ranks above every other group in the population.

| Columns | What varies | What the interval covers |
| --- | --- | --- |
| [`joint_lo`, `joint_hi`](/results/group_gap_bootstrap.csv) | Source sample and threshold | All eligible groups and all detectors with archived scores for one attribute on one full dataset |
| [`bootstrap_lo`, `bootstrap_hi`](/results/group_gap_bootstrap.csv) | Source sample and threshold | All eligible groups for one detector and attribute on one full dataset |
| [`fixed_lo`, `fixed_hi`](/results/group_gaps.csv) | Real clips, assuming independent trials and a fixed threshold | All eligible groups for one detector and attribute on one evalset |

**Paired bootstrap.** We draw 4,361 base videos on HiDF or 500 source people on FakeAVCeleb with replacement, keeping each source’s clips and edits together. Each of 2,000 draws uses the same sources across detectors. We refit each detector’s overall EER threshold on the scored clips, then compute each eligible group’s signed difference from the pooled rest. The groups stay fixed, including those that did not have the highest observed rate.

For each draw we take the largest absolute change from the original differences across groups, and for the joint interval also across detectors. The 95th percentile of those changes gives the margin on either side of the observed gap. These are approximate simultaneous intervals. See [Cherian and Candès on simultaneous fairness inference](https://arxiv.org/abs/2305.03712) for the statistical background.

The bands apply separately to each dataset and attribute. They assume independent sources. HiDF identifies a base video, so repeated appearances of a person in different videos can still matter. FakeAVCeleb groups by the source person, leaving possible dependence through reused donors. Neither analysis corrects for clips the detector failed to score or for who appears in the dataset.

**Fixed-threshold check.** All reported gaps have a count-based interval. For each of the *k* eligible groups we compute [Clopper–Pearson bounds](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2119.pdf) with tail probability 0.05/(2*k*), a [Bonferroni correction](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm). Subtract the pooled upper bounds of the other groups from the selected group’s lower bound, and reverse the bounds for the upper limit. Pool by scored real counts. These bounds can be conservative under the binomial assumptions. They are a sensitivity check when clips share speakers or the threshold was fitted on the same data.

### Checking what drives a gap

The [sensitivity analysis](/results/gap_drivers.csv) follows the Indian group on [HiDF](results.md#video-hidf) and the South Asian group on [FakeAVCeleb](results.md#face-swaps-lip-sync-and-cloned-voices-fakeavceleb) across every detector with full archived scores. We keep the same group even if another group has a higher false-positive rate after adjustment.

- **HiDF.** Within each base ID prefix, subtract the other groups’ pooled false-positive rate from the Indian group’s. Average the two differences using the Indian group’s share of scored real clips in each prefix. This asks what the gap would be if both sides had the Indian group’s mix of clips.
- **FakeAVCeleb.** Compare only original interviews, leaving out copies with real video and cloned speech. This tests whether counting both versions drives the gap. It cannot isolate an effect of speech on a video detector.
- **Intervals.** Keep the full run’s threshold for both comparisons and refit it in every paired draw. Compute [joint intervals](#uncertainty-in-false-alarm-gaps) separately for the observed gap, adjusted gap and change between the two, taking the largest error across all groups and detectors in each dataset. These are exploratory checks. The intervals do not account for choosing adjustments after seeing the data.
- **Additional checks.** Repeat the weighting over combinations of available age and gender labels, or over [detection characteristics](/results/hidf_face_checks.csv) on HiDF. Use only strata represented on both sides and report the retained group size. For a stricter threshold allow at most 5% of scored real clips across the full run to be flagged, keeping ties together. These checks have point estimates only.

### Image quality and recording conditions

The [recording analysis](/results/picture_conditions.csv) follows the five detector and dataset combinations identified by the joint intervals. We use original genuine videos only. We separate HiDF by file family and keep the most common resolution in each set, retaining all focal clips. All are H.264. Within each set we keep the full-run EER thresholds and weight the pooled comparison clips to match the focal means using entropy balancing. This changes their weights as little as possible in relative entropy while matching nine means.

- **Pictures.** Average over eight evenly spaced native frames. Measure grayscale brightness and contrast, saturation, sharpness (log of one plus Laplacian variance), residual after a median filter and intensity steps across eight-pixel boundaries relative to other steps.
- **Files.** Include frame rate, frame count and total file bits per pixel per frame. This last measure includes sound and container overhead. Scene content affects every picture measure. We cannot recover camera settings, physical lighting or the original compression history.
- **Support and uncertainty.** Effective comparison sizes after weighting are 2,431 for HiDF *c*, 175 for *f* and 273 for FakeAVCeleb. Resample originals within each side 1,000 times, refitting weights in every draw. The change is the raw gap minus the balanced gap on the same videos.

For the [controlled FTCN pilot](/results/ftcn_quality.csv) we sampled 16 Indian and 16 other originals per family before looking at scores. We fixed the face alignment and changed the first 32 usable frames together. Each edit starts from the original 224 × 224 inputs. We resize to 112 × 112 and back, apply Gaussian blur (σ = 1.2 pixels), round-trip each frame through JPEG at quality 70, or multiply RGB values by 0.75 or 1.25 with clipping. Resample 2,000 times within the four sampling cells, keeping each original and all its edits together. Report the mean score change and the difference in that change between groups.

Both checks use exploratory, pointwise 95% percentile intervals. They omit selection and threshold uncertainty. The [joint intervals](#uncertainty-in-false-alarm-gaps) remain the primary evidence for which groups have higher false-alarm rates.

### Face characteristics and false alarms

The [face analysis](/results/face_conditions.csv) uses the same genuine videos, format restrictions, thresholds and weighting procedure as the [recording analysis](#image-quality-and-recording-conditions). For each video we sample up to 32 uniformly spaced frames, independent of which frames a particular detector scores. We use the largest SCRFD detection in each frame. We require both eye centres inside the frame, in left-to-right order and at least eight pixels apart. An unstable axis can distort all the distances that depend on it.

On HiDF we used 139,470 of 139,552 sampled frames, retaining every original. On FakeAVCeleb we used 15,862 of 16,000 frames. One interview had no detected face and already lacked a detector score. All 494 interviews in the common format were retained. Matched interviews contribute to both datasets, with each dataset’s own labels. The [group means](/results/face_measures.csv) cover the scored clips at each common resolution.

| Set of measures | What we measure |
| --- | --- |
| Geometry | Median absolute tilt of the eye line and median nose position relative to the eye midpoint, horizontally (absolute) and vertically, in units of eye separation |
| Movement | Median speed of the eye midpoint, change in signed horizontal nose position and change in mouth width. Distances use eye separation as the unit. Each step uses the actual elapsed time between usable frames. |
| Framing and detection | Mean detection confidence, mean fraction of the face box outside the image and median box width relative to frame width |
| Face appearance | Inside an oval aligned to the eyes, average grayscale level, contrast, absolute left–right difference and log sharpness. Also the variation of mean level over time. |

We balance each set of means separately, then all 14 face measures together and finally include the nine whole-video measures. The separate changes can overlap and should not be added together. We refit the weights in 1,000 stratified resamples and report pointwise 95% intervals with the full-run thresholds fixed. When any draw fails to balance the means, we retain the estimate on the observed sample and omit intervals that require the failed adjustment. An observed association can reflect facial proportions, pose, camera movement, landmark errors or image processing. The available labels do not identify natural occlusions or physical lighting.

**Controlled FTCN check.** We use the same 64 aligned windows as in the [image pilot](#image-quality-and-recording-conditions). We reverse time or repeat frame 17 throughout. For the [masking test](/results/ftcn_face.csv), each frame receives the same 128 × 32 mid-gray band centred on the template eyes, mouth or upper crop. Comparing against the upper band controls for covering an equal area and adding edges. A fixed mask can miss the intended feature as the face moves. All changes are paired within window. In addition to the pointwise intervals, we use the 95th percentile of the maximum absolute bootstrap deviation over both families and seven contrasts to compare responses between groups.

### Frame timing and alignment stability

**Measurements on genuine videos.** We use consecutive frames from the start of every HiDF original, up to 100 per video. We interpolate unreliable landmarks only for the movement filter and skip adjacent pairs with either detection missing or unstable. This leaves 339,276 frames and 334,883 pairs. We keep the [same resolution and family restrictions](#image-quality-and-recording-conditions). The FakeAVCeleb comparison uses only matching interviews with the same frame measurements, keeping FakeAVCeleb’s own labels and thresholds. This subset overlaps HiDF completely.

- **Landmarks.** Fit translation, scale and rotation to the five detected points. Measure rapid changes in those three quantities and the residual shape by subtracting a five-frame weighted average (weights 1, 4, 6, 4, 1 divided by 16). Use the median magnitude per clip. Rotation is in degrees and the other measures use the median fitted eye separation as the unit. Both real motion and tracking error can contribute.
- **Pixels.** Compare adjacent usable frames. On a 64 × 64 face region registered separately in each frame, measure mean absolute grayscale change, change in average brightness and change in fine detail using the Laplacian. On the full native frame, measure change in intensity steps at eight-pixel boundaries relative to adjacent steps, and count exact grayscale repeats. These are proxies for temporal artifacts. They cannot identify the encoder or distinguish camera motion from facial movement.
- **Gaps.** Balance landmark measures and pixel measures separately, then together. The [gap estimates](/results/temporal_conditions.csv) follow the [face analysis](#face-characteristics-and-false-alarms), including its pointwise uncertainty checks. The [rank comparison](/results/temporal_measures.csv) asks how often a genuine clip flagged as fake has a higher value of a measure than a correctly classified one, giving half credit for ties.

**Controlled edits.** FTCN normally fits one transform across a 32-frame window. On the [same 64 windows](/results/ftcn_temporal.csv), we round the rapid movement of the aligned landmark centre to whole pixels and cap each axis at four pixels. We shift each frame to counter that movement or double it, reflecting pixels at the borders. A second test compares a constant one-pixel horizontal shift with alternating one pixel left and right. The cadence check repeats every other frame twice and averages scores for both starting phases. A fixed random permutation reorders the same 32 frames.

We also repeat frame 17 throughout and vary only one property on alternating frames. We shift it horizontally by ±1 pixel, change RGB values by ±2 with clipping, or alternate JPEG qualities 70 and 95. The reference for each of these changes is the frozen frame. These artificial changes test sensitivity and do not reproduce native video compression.

We keep all edits of each window together in 2,000 stratified bootstrap draws. We calculate joint 95% margins across 12 comparisons in both families separately for mean score changes and for differences in response between groups. Each margin is the 95th percentile of the largest absolute deviation in a draw. These are changes in detector scores on a single window per video. Full-video false-alarm rates use the original unedited runs.

**Shuffle follow-up.** After seeing a group difference on the *f* interviews, we took all 18 remaining originals in HiDF’s Indian group and randomly selected 18 unused comparison originals. We used three fresh permutations per window and averaged the three scores before resampling clips within groups. The [follow-up table](/results/ftcn_shuffle.csv) gives pointwise intervals for the difference in mean score changes, Indian minus comparison group. These clips were held out of the controlled pilot only. Changing the permutation protocol also limits direct comparison.

## Contamination verdicts

Before scoring, the contamination guard (`eval.contamination.check`) compares the model's `training_data` with the evalset's datasets and everything they derive from. Every result carries the verdict:

| Verdict            | Meaning                                                                                        | Effect                                   |
| ------------------ | ---------------------------------------------------------------------------------------------- | ---------------------------------------- |
| `clean`            | no known overlap (training on a dataset's train split and testing on its test split is clean)  | normal                                   |
| `source_overlap`   | pretraining data or a shared source corpus overlaps (e.g. Common Voice in XLS-R's pretraining) | reported with a warning                  |
| `overlap_excluded` | the model trained on this dataset, but the items it saw are listed, so they're excluded        | evaluated on the rest                    |
| `contaminated`     | the model trained on this dataset, or on one it includes, and the items it saw aren't known    | refused unless `--force`; never headline |

What it refuses today:

| Models | Refused on | Why |
| --- | --- | --- |
| HAVIC | FakeAVCeleb | fine-tuned on an unpublished 70% of it |
| MRDF | FakeAVCeleb | fine-tuned from a public checkpoint whose data isn't named, most likely this set |
| HAVIC and MRDF | HiDF, full and quick | [Shared originals](results.md#video-hidf) with FakeAVCeleb and no list of training items. MRDF’s exposure remains an assumption. |
| GenConViT | Celeb-DF v2 (`celeb_df_v2_test`) | trained on a random split of it, so the official test videos may be among them |
| GenConViT | Celeb-DF++ (`celeb_df_pp_test`) | its real videos, and 340 of its fakes, are Celeb-DF v2's |
| GenConViT | FaceForensics++ (`ffpp_test`) | trained on it, with no training split recorded |
| TALL-Swin | FaceForensics++ (`ffpp_test`) | as MRDF: its starting checkpoint most likely saw this set |
| AASIST3, DF Arena 500M and 1B, both AntiDeepfake models | MLAAD (`mlaad_*`) | trained on it |
| DF Arena 500M and 1B, both AntiDeepfake models | ASVspoof 2019 LA eval | DF Arena doesn't name its training partitions; AntiDeepfake trained on all of it |

TALL-Swin, AVFF and MRDF get `source_overlap` on both MAVOS-DD subsets: they trained on its other languages, so they know most of its generators but none of its Hindi or German videos.

AVH-Align is the one `overlap_excluded` case. Its authors list the 50,000 real AV-Deepfake1M clips used in its training, `scripts/seen_clips.py` turns that into a list under `DTB_ROOT/splits/`, and scoring leaves out every item made from a listed clip (382 of the quick share's 2,000). HAVIC could be handled the same way if its authors published their split.

Our own fine-tuned checkpoints list their training items (`items_file`), so the guard covers them exactly.

Its blind spot: it compares datasets, not generators, so a model that trained (through some other dataset) on the TTS system behind an evalset's fakes still gets `clean`. The [generator check](results.md#generator-level-contamination-check) looks at how much that matters.

## Reused scores

Some evalsets hold the same clips and differ only in which track decides the label, or are a sample of a full set. A detector's score for a clip doesn't depend on the label, so `scripts/reuse_scores.py` copies the scores it already gave those clips and `evaluate.py` applies the new labels. The run's `provenance.json` names the source run (`scores_from`), and its compute numbers are blank. Checked on 25 video models on InDeepFake: every AUC matched the one from scoring the same clips separately, to three decimals.

## Shortcut probe

For every cross-corpus evalset, and every same-corpus South Asian one with sound: a cross-validated logistic regression on trivial features only, its AUC reported next to the detectors'. If the probe alone scores high, the evalset measures the corpus, not fakeness. Code: `src/deeptrace_bench/eval/shortcut.py`, `scripts/shortcut.py`; it runs on SPARK as deeptrace-experiments' `shortcut` stage.

| Feature | What it is |
| --- | --- |
| `duration_s` | clip length |
| `rms_db` | overall loudness |
| `silence_ratio` | share of 25 ms frames more than 40 dB below the loudest |
| `spectral_rolloff_hz` | mean 85% rolloff of the non-silent frames, at 16 kHz |
| `spectral_bandwidth_hz` | mean spread around the spectral centroid, same frames |
| `original_sample_rate` | the file's rate before resampling to 16 kHz |

Five stratified folds (seed 0), standardised features, out-of-fold scores, a 95% bootstrap interval, and each feature's own AUC (as max(AUC, 1 − AUC)) so the giveaway can be named. The probe runs twice, with every feature and without `original_sample_rate`, since detectors hear every clip at 16 kHz (`audible_auc`; not yet run on the cross-corpus sets).

A video evalset is probed on its picture instead, from eight evenly spread frames: the file's frame size, frame rate, length and bits per pixel, and the frames' sharpness, noise, blockiness, brightness, contrast and saturation. The probe scores all of them, the file's alone (`file_auc`), the picture's alone (`picture_auc`) and the picture's in the outer eighth of the frame alone (`edge_auc`), and each fake method against all the real clips. Frame size, rate and bits per pixel don't reach a detector directly, but they shape what a face crop looks like. It has run on InDeepFake and FakeAVCeleb.

Unreadable clips are counted by status. Per-item features stay in the store (`DTB_ROOT/shortcut/<evalset>/`); `--publish` writes the aggregates to `results/shortcut/<evalset>.json`.

## South Asian recordings in circulation

E7 asks how often a frozen detector flags manipulated and genuine recordings that reached South Asian audiences. This is the proposed protocol. No E7 sample has been frozen. [Deepfake-Eval-2024](results.md#audio-in-the-wild-on-deepfake-eval-2024) remains an international comparison because it lacks regional evidence for individual recordings.

### Selecting recordings

| Check | Evidence needed before inclusion |
| --- | --- |
| Circulation | A Deeptrace `found_in_wild` item with a traceable post, platform, capture date and original or archive reference. Match the exact file and hash to the post. Check that a linked video is the version described, since a fact-check may also link the genuine source. Exclude material made for the study. |
| Region | Evidence in the post, local reporting or corroborated event context that the intended audience is in Afghanistan, Bangladesh, Bhutan, India, Maldives, Nepal, Pakistan or Sri Lanka. Record the evidence privately. Language, appearance and the location of a fact-checker alone cannot establish this. |
| Language | At least one reviewer who understands the speech verifies it by listening. Keep mixed speech separate, preserve all supported language codes and leave unknown or absent speech out of single-language comparisons. Captions alone do not establish spoken language. |
| Permissions | Document the basis for collection, platform permissions, ethics coverage, consent where required, permitted storage and processing sites, and permission to report aggregates. Apply the [participant data policy](data_policy.md#data-collected-through-deeptrace). Public availability alone is insufficient. Exclude withdrawals, minors, sexual content, high privacy risk and unresolved clearance. Recheck before scoring and release. |
| Genuine controls | Verify each unchanged recording against an attributable original or independent corroboration. Prefer the source recording of the fake. Otherwise match within language, platform, capture setting, duration and compression as closely as possible. Record remaining differences. Keep ordinary edits and misleading captions in separate controls. Silence about AI in a fact-check cannot establish authenticity. |

Two reviewers who did not collect the item independently assess picture and speech, blind to detector outputs, lead categories and each other's answers. Record evidence for each track. Use `real`, `fake`, `unsure` or `absent`, plus the supported AI manipulation types. A cloned voice over unchanged footage is fake for audio and real for video. A third reviewer examines disagreements against the source and records a reason. Preserve original decisions and count disagreements and unresolved tracks separately. Exclude unresolved tracks and claims based only on reviewer impressions. A joint test needs both tracks present and resolved, with either manipulated track making the clip positive.

For a localized edit, record the track and evidence-backed start and end in seconds from the beginning of the submitted version. Keep uncertain boundaries unknown. A missing interval does not imply full-length manipulation. Score the complete circulating version without selecting windows from the labels.

### Checking the sample before scoring

With authorized access to a pinned v4 research table on the Hub, run `uv run scripts/audit_deeptrace.py REPO REVISION` with the full commit hash. The [audit](/scripts/audit_deeptrace.py) reads one CSV and file metadata only. Keep its counts private for review. It checks filename and SHA-256 against the file inventory, detects missing fields and invalid intervals, and counts per-track agreement by distinct reviewer IDs. Counts describe the input, including items later excluded. IDs alone cannot establish independent review or permission.

1. Collapse identical files. Link original posts, source recordings, pairs, reposts, crops, re-encodes and edits across platforms. Review perceptual matches and shared excerpts privately where authorized. The audit follows exact hashes, URL matches, `pair_id` and supplied near-duplicate groups transitively. Missing links can hide overlap.
2. Reserve genuine calibration recordings (`val`) separately from evaluation (`test`). Join source groups through known subject and source identities across languages and tracks. Keep each connected group on one side. Resolve every detected crossing before freezing. Report unknown identities and incomplete source coverage. Zero detected crossings with missing IDs or split assignments cannot establish independence.
3. Freeze a versioned private manifest, label decisions, exclusions, source groups, matches, splits, detector roster, weight hashes and preprocessing before looking at scores. Apply the [contamination checks](#contamination-verdicts). Record counts from leads through inclusion by platform, language, region and manipulation. Report inaccessible posts, substitutions, unmatched controls and gaps in reviewer coverage. Fact-check selection, surviving posts and language coverage limit generalization. The sample cannot estimate prevalence.

### Reporting E7

Use the [strict cutoff rule](#transferring-audio-cutoffs) at the benchmark's 5% false-alarm reference on genuine calibration scores only. Freeze one cutoff per detector and input task across evaluation groups. Never choose a cutoff from the evaluation labels. Report the achieved calibration rate and the held-out false-alarm rate separately.

For each supported language and manipulation type, show clips and distinct sources, failures by class, detected fakes over scored fakes and false alarms over scored matched controls. Identify reused controls and count each clip once in totals. Before scoring, count independent groups on each side of each planned comparison. For E7 we propose applying the [small-group threshold](#metrics) to independent groups as well as clips. With fewer than 30 groups per class before or after failures, limit that comparison to coverage counts. This screening rule does not guarantee precision. For 95% percentile intervals, use 2,000 bootstrap draws with seed 0. Resample connected source and identity groups with replacement, keeping related clips together. Draw calibration and evaluation groups separately, re-estimate the cutoff on each calibration draw and use the same held-out draws across detectors. Report unstable or undefined estimates as such. Release only reviewed, non-identifying aggregates under the [data policy](data_policy.md).

## Fine-tuning splits

`splits.identity_safe_split` links items sharing a `subject_id` or `source_subject_id` and keeps each linked group in one split, so no face or voice is on both sides. Seed and code are in git; assignments in `DTB_ROOT/splits/`.

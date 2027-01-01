---
title: "Progress"
description: "Where the benchmark stands, what each round of work added, and what comes next"
---

## Where things stand

As of 2027-01-01:

- **Coverage.** All 43 detectors have published runs and pass the [check against the original code](models.md#parity). Compare [speech](results.md#grid-speech) or [faces and audio-visual clips](results.md#grid-faces).
- **False alarms.** On [HiDF](results.md#video-hidf), GenD flagged 25 of 90 genuine clips in the Indian group. Some footage also appears in FakeAVCeleb, so the two tests share evidence.
- **Speech.** [Cutoffs set on genuine speech](results.md#do-audio-cutoffs-travel) can exceed their false-alarm limit on a new collection. On SEA-Spoof, [averaging three detectors](results.md#does-combining-detectors-help) caught more fakes within the 5% budget in both languages.
- **International comparison.** All eleven audio detectors scored [Deepfake-Eval-2024](results.md#audio-in-the-wild-on-deepfake-eval-2024). It has no country or language labels per clip, so we keep it separate from regional comparisons.
- **Limits.** Score direction remains uncertain for [NPR and AVFF](models.md#status). The [current rules](evaluation.md) exclude cross-corpus tests from headline findings while the team reviews the [reporting decisions](#next).
- **Data access.** We are still waiting for [DF-Platter](catalog.md#dataset-dfplatter) and [ILLUSION](catalog.md#dataset-illusion).

## Timeline

### 2027-01-01 · Simulated sharing

- In a [paired pilot](results.md#simulated-sharing), noise at 10 dB followed by encoding changed 61 of 119 AASIST decisions on fake Urdu clips. Detection rose for VITS and fell for Tacotron.
- Xception caught eight of 50 face swaps on the original videos, six after the control encode and none after heavy H.264 compression.

### 2027-01-01 · Combining speech detectors

- We [compared voting and averaging](results.md#does-combining-detectors-help) with the strongest single detector on development speech. At the 5% budget, averaging caught 109 more Hindi and 277 more Tamil fakes on held-out clips. Voting exceeded both Tamil false-alarm limits.

### 2027-01-01 · Transferring speech thresholds

- We froze cutoffs at 1% and 5% false-alarm limits and [tested them on held-out speech](results.md#do-audio-cutoffs-travel). At 5%, seven of eleven detectors exceeded the limit going from Tamil to Hindi on SEA-Spoof and three in the reverse direction.
- The comparison includes all twelve IndicSynth languages and Urdu CSALT. Intervals account for estimating each cutoff and group clips by speaker where IDs are available.

### 2026-12-30 · Brief fakes and shared misses

- In a [controlled test](results.md#audio-in-the-wild-on-deepfake-eval-2024), averaging eight windows hid most single fake windows. On complete Deepfake-Eval-2024 recordings, taking the maximum instead helped five detectors and hurt six. DF Arena 1B caught 49.1% instead of 39.5% at a 5% false-positive limit.
- All eleven detectors missed the same 352 fakes using their original means. Matching recordings by codec and length left no clear differences in five measured audio properties.

### 2026-12-29 · An international reference for audio

- All eleven audio detectors scored every clip on [Deepfake-Eval-2024](results.md#audio-in-the-wild-on-deepfake-eval-2024), for 21,780 predictions. We report the results separately from South Asian comparisons because the release has no country or language labels per clip.
- DF Arena 1B led on AUC (0.822). At a 5% false-positive limit, it caught 321 of 813 fakes. The access terms permit evaluation only, so we skipped the shortcut probe, which trains a classifier.

### 2026-12-28 · False alarms by group

- The [group gap](evaluation.md#metrics) compares the highest false-alarm rate with the rate on the other groups pooled. Existing scores give 776 comparisons across 435 runs.
- Among 24 face detectors, the Indian group has the highest rate for 11 on [HiDF](results.md#video-hidf). The South Asian group has the highest rate for 14 on [full FakeAVCeleb](results.md#face-swaps-lip-sync-and-cloned-voices-fakeavceleb), including one tie.
- After accounting for the choice of group and detector, the [joint 95% intervals](evaluation.md#uncertainty-in-false-alarm-gaps) for those groups stay above zero for three face detectors on HiDF and two on FakeAVCeleb. The check uses archived scores for 21 of the 24 face detectors on HiDF and all 24 on FakeAVCeleb.
- Matching the mix of [HiDF base videos](results.md#video-hidf) reduces FTCN’s gap from 22.0 to 1.9 points. Forensics Adapter and GenD still show gaps within both types of clip. Removing cloned-audio copies on [FakeAVCeleb](results.md#face-swaps-lip-sync-and-cloned-voices-fakeavceleb) barely changes Effort’s or NPR’s gap.

### 2026-12-28 · Image quality and shared interviews

- [HiDF shares 392 original videos](results.md#video-hidf) with FakeAVCeleb. The grid now excludes HAVIC and MRDF on HiDF and warns about AVH-Align. The same three face detectors retain positive joint intervals for the Indian group.
- Balancing [recording measures](evaluation.md#image-quality-and-recording-conditions) leaves the gaps for Forensics Adapter, GenD and [Effort](results.md#face-swaps-lip-sync-and-cloned-voices-fakeavceleb) largely unchanged. On 64 genuine videos, blurring the face or reducing its resolution raises FTCN’s score.

### 2026-12-28 · Face characteristics

- Balancing [face measurements](evaluation.md#face-characteristics-and-false-alarms) widens the GenD and Forensics Adapter gaps on [HiDF’s 512 px clips](results.md#video-hidf). The reduction for Effort on [FakeAVCeleb](results.md#face-swaps-lip-sync-and-cloned-voices-fakeavceleb) is uncertain.
- Repeating a single frame sharply lowers FTCN’s scores on shared interviews. Masking eyes or mouths has a similar average effect to masking an equally sized band above the eyes. The differences remain uncertain.

### 2026-12-28 · Frame timing and alignment stability

- On [HiDF](results.md#video-hidf), an alternating one-pixel shift pushed FTCN’s scores close to 1. Correcting rapid movement in integer steps also raised scores. A group difference under shuffling was uncertain on 36 new windows.
- Balancing [landmark and pixel changes](evaluation.md#frame-timing-and-alignment-stability) left the GenD and Forensics Adapter gaps largely intact. The reduction for Effort on the [shared interviews](results.md#face-swaps-lip-sync-and-cloned-voices-fakeavceleb) was uncertain.

### 2026-12-28 · The shortcut probe on every South Asian speech set, and on two face sets

- The [shortcut probe](results.md#the-shortcut-probe) now covers all 22 same-corpus South Asian audio sets, with a second score that leaves out the file's sample rate, which detectors never see. Eight sets stay at 0.87 or more, led by IndicSynth Marathi and Bangla voices (both 0.974); InDeepFake's audio is at 0.949.
- SEA-Spoof (0.696 and 0.710) and IndicTTS (0.699) are the cleanest. On IndicTTS the best detector scores 0.997, so it hears more than loudness and silence.
- **Decided:** every same-corpus set stays in the headline, with its probe score beside it as the first row of the speech grid.
- IndicSynth's fakes are 3 to 9 dB louder than its real speech in all twelve languages.
- The probe now reads video too. On [InDeepFake](results.md#indian-face-swaps-and-cloned-voices-indeepfake) each method leaves a processing trace (0.980 or more), but on [FakeAVCeleb](results.md#face-swaps-lip-sync-and-cloned-voices-fakeavceleb) the trace is stronger and detectors still miss its lip-sync, so processing doesn't look like why InDeepFake's lip-sync is easy.

### 2026-12-27 · Voice-and-face detectors on HiDF and German

- The six detectors that read voice and face together are now scored on [HiDF](results.md#video-hidf), whose fakes keep the original voice. It doesn't help them: LipFD leads at 0.685, while the best face detectors pass 0.9.
- MAVOS-DD German has an audio-visual column, scored by all 43 detectors. [AVFF leads at 0.901](results.md#the-language-control-mavos-dd-german), and five of the six voice-and-face detectors score within 0.04 of their Hindi results. The face detectors were scored again for it and match their earlier German scores within 0.003.
- [AVH-Align is scored on AV-Deepfake1M](results.md#edits-of-a-fraction-of-a-second-av-deepfake1m), its training dataset, without the clips it learned from: 0.764.
- With every detector counted, the false-alarm gap for real South Asian faces on [FakeAVCeleb](results.md#face-swaps-lip-sync-and-cloned-voices-fakeavceleb) holds for 21 of 24 face detectors. On [InDeepFake](results.md#indian-face-swaps-and-cloned-voices-indeepfake), false alarms no longer lean clearly towards women. On South Asian speech, [Nes2Net-X](results.md#nes2net-x-lands-with-the-other-xls-r-models) is second to XLS-R + SLS among the four XLS-R models on 17 of nineteen sets.
- Detectors shared GPUs in this round, so its times and energy figures run high.

### 2026-12-26 · Every pair scored, and 13 datasets dropped

- **The grid is complete.** 109 new results fill every blank: TALL-Swin, AVFF and MRDF on every set planned for them, the 19 detectors trained on FF++ on its test split, and the video and audio models on the audio-visual shares of InDeepFake and AV-Deepfake1M. 72 of them [reuse scores](evaluation.md#reused-scores) the detector had already given the same clips.
- [MAVOS-DD's own detectors](results.md#detectors-trained-on-mavos-dds-other-languages) show that knowing the generators helps in a new language: AVFF leads the Hindi audio-visual set (0.860). They fail almost everywhere else, partly because AVFF reads low-rate sound as fake.
- [On FF++, their home set](results.md#face-swaps-and-reenactment-faceforensics), the 19 detectors have a median of 0.919, against 0.603 on MAVOS-DD Hindi. Even there, most miss the one method they weren't trained on.
- [AV-Deepfake1M's files give its fakes away](results.md#edits-of-a-fraction-of-a-second-av-deepfake1m): the fakes were saved with a different version of ffmpeg from the real clips. MRDF's 0.988 there is probably that.
- **13 datasets we won't score are no longer tracked** ([why](catalog.md#looked-at-and-left-out)). DF-Platter and ILLUSION stay until 2027-01-10, then go too if the data isn't in hand.
- Two checks are closed. SBI's gap to the Celeb-DF++ paper seems to come from the paper's own SBI, which is also weaker on Celeb-DF v2, and OpenCV and PyAV decode our videos identically on the cluster.

### 2026-12-26 · Three new detectors, Celeb-DF++, AV-Deepfake1M and all of IndicSynth

- [Celeb-DF++](results.md#newer-fakes-on-familiar-videos-celeb-df) puts the models that read motion on top (RealForensics 0.975), but the file format gives most of its fakes away: every real video is MPEG-4 and 4,500 of the 5,240 fakes are H.264. Its scores need that caution.
- On [AV-Deepfake1M](results.md#edits-of-a-fraction-of-a-second-av-deepfake1m), whose fakes change about 0.35 seconds of a clip, the face detectors are close to chance (0.46 to 0.59) and the best speech detector reaches 0.740.
- [IndicSynth in eight more languages](results.md#indicsynth-in-eight-more-languages-the-tiers-hold) (Gujarati, Kannada, Malayalam, Marathi, Odia, Sanskrit, Tamil and Telugu) repeats the earlier four: the post-trained models score 0.990 or more and the AASIST pair is backwards.
- [Nes2Net-X](results.md#nes2net-x-lands-with-the-other-xls-r-models) lands with the other XLS-R models. [Forensics Adapter](results.md#forensics-adapter-beside-the-other-face-detectors) is strong on face swaps, weak on talking heads, and flags real South Asian faces more often than others.
- [NPR](results.md#npr-compression-removes-the-trace-it-reads), which looks for the traces of image generators, is at or below chance on most sets. It works on the images it was built for and fails once they are saved as JPEG, so read its scores as a compression result.
- The records of 109 of these 232 runs say the code was modified (`repo_dirty`). The one changed file was a summary of the IndicSynth manifest, `results/manifests/indicsynth.json`, rewritten by a job preparing other languages. The code and configs matched the commit.

### 2026-12-25 · INDIFACE's scores aren't about compression

- Its fakes were saved once more than its real clips, so the real clips were re-saved the same way and scored again with seven detectors. AUC moves by at most 0.016 for five of them, SBI drops by 0.018 and Xception rises by 0.039 ([Results](results.md#indian-faces-swapped-onto-indian-video-indiface)).
- Whole-picture traits such as sharpness and blockiness barely separate its fakes from its real clips (AUC 0.53). Ghost's fakes are easier to tell by simple traits than SimSwap's.

### 2026-12-24 · INDIFACE and IndicSynth Punjabi

- [INDIFACE](results.md#indian-faces-swapped-onto-indian-video-indiface) is the hardest face-swap set here for most detectors. The median face detector scores 0.716, against 0.979 on InDeepFake; GenD holds up best (0.950). The better detectors nearly always rate a fake above the clip it was made from, but their scores vary too much between videos for one threshold.
- INDIFACE is small: 1,836 fakes on 116 real clips from 39 videos. It also ships blurred, noisy and brightness-shifted copies of its real clips, left out because no fake was altered that way.
- [IndicSynth Punjabi](results.md#indicsynth-bengali-urdu-and-punjabi-repeat-the-hindi-picture), the first labelled Punjabi speech here, repeats the other IndicSynth sets: the post-trained models score 0.996 or more and the AASIST pair is backwards (0.31 and 0.33).

### 2026-12-24 · SEA-Spoof, FaceForensics++ and five more detectors on the full video sets

- [SEA-Spoof](results.md#sea-spoof-commercial-voices-get-past-the-top-detectors) is the first same-corpus South Asian speech set to leave the strongest detectors short of the ceiling. They score 0.883 to 0.973, and miss far more clips from ElevenLabs, HeyGen and MiniMax than from the set's other generators.
- On [FaceForensics++](results.md#face-swaps-and-reenactment-faceforensics), the DFDC winner (0.789) and UnivFD (0.744) catch most face swaps but miss 46 to 66% of the reenactment clips.
- GenD, the DFDC winner, FTCN, LipForensics and RealForensics complete the full InDeepFake, GenVideo-Val and FakeAVCeleb sets. The [false-alarm gap](results.md#face-swaps-lip-sync-and-cloned-voices-fakeavceleb) for South Asian faces holds for 18 of 21 face detectors.

### 2026-12-23 · New speech and video evaluations

- The [FaceForensics++](catalog.md#dataset-ffpp) and [SEA-Spoof](catalog.md#dataset-sea_spoof) protocols use 840 test videos and 120,811 speech clips. The 71,171 Hindi clips (21,248 real) and 49,640 Tamil clips (13,434 real) span all three release splits. Seven of the ten speech models have a possible source overlap through pretraining.
- The full InDeepFake, GenVideo-Val and FakeAVCeleb comparisons add GenD, the DFDC winner, FTCN, LipForensics and RealForensics. For each run, check how many videos the model could score alongside its AUC.

### 2026-12-22: full video evaluations and face detection coverage

- On [InDeepFake](results.md#indian-face-swaps-and-cloned-voices-indeepfake), 14 of 16 detectors that use face crops scored within 0.003 AUC of their quick-subset results. The largest change was 0.007 for UnivFD.
- All 23 video detectors have scored [FakeAVCeleb’s audio-visual subset](results.md#face-swaps-lip-sync-and-cloned-voices-fakeavceleb). On the full video set, 15 of the 16 detectors that use face crops flagged more genuine South Asian videos as fake than the average for the other four groups.
- On [GenVideo-Val](results.md#reproductions), each of the 16 detectors that use face crops could score only 9,968 of 18,584 clips. GenD (PE L/14) had the highest AUC among those detectors.

### 2026-12-21: the video models on FakeAVCeleb's audio-visual share

- 15 video models are scored on FakeAVCeleb's audio-visual share, where a third of the fakes are cloned voices over real video. The face models score 0.77 to 0.84 because they miss 60 to 75% of those clips, which they can't see, while catching nearly every face swap; UnivFD scores 0.64 and DeMamba 0.59 ([Results](results.md#face-swaps-lip-sync-and-cloned-voices-fakeavceleb)).
- 12 of the 15 flag more real South Asian videos as fake than the other groups' average, as on the video share; GenD PE-L (37% against 21%) and EfficientNet-B4 (36% against 23%) are past noise.
- D3, GenConViT, SPSL and Effort failed with `CUDA driver initialization failed` partway through the job, RealForensics was cut off at the 24-hour limit, and LipForensics, GenD and FTCN didn't start. Those eight pairs, and the full-set waves s18 to s20, go to Curnagl instead of SPARK.

### 2026-12-20: InDeepFake done

- RealForensics (0.978), LipFD (0.873) and AVAD (0.640) finish InDeepFake. RealForensics misses 21% of DeepFaceLab's clips like the other temporal models; both lip-sync-minded audio-visual models catch nearly all the Wav2Lip clips but miss most face swaps (LipFD 56 to 62% of FSGAN and DeepFaceLab, AVAD 58 to 64% of every face swap), as on FakeAVCeleb ([Results](results.md#indian-face-swaps-and-cloned-voices-indeepfake)).
- One pair's rerun, XLSR-Mamba on InDeepFake's audio, failed with `CUDA driver initialization failed` while the rest of the job ran; its earlier score stands. Next on SPARK: the video models on FakeAVCeleb's audio-visual share (s17).

### 2026-12-19: InDeepFake's slow video models and two audio-visual ones

- The DFDC winner (0.997), GenConViT (0.991) and LipForensics (0.971) are scored on InDeepFake's quick share, so 20 video models sit at 0.957 to 0.999. LipForensics, which reads only the mouth, catches nearly every lip-sync clip but misses 29% of DeepFaceLab's ([Results](results.md#indian-face-swaps-and-cloned-voices-indeepfake)).
- On the audio-visual share HAVIC scores 0.958, missing 48% of DeepFaceLab's clips and almost none of the lip-sync; AVH-Align is below chance (0.325), as it was at chance on MAVOS-DD Hindi.
- HAVIC alone took 10 hours and LipFD was cut off a fifth of the way through, so RealForensics, LipFD and AVAD are ordered again.

### 2026-12-18: the rest of InDeepFake's frame models

- Six more video models are scored on InDeepFake's quick share. FakeSTormer (0.976), LAA-Net (0.974), FTCN (0.966) and UnivFD (0.957) join the other face models near the ceiling; FTCN misses 28% of DeepFaceLab's clips, and UnivFD and LAA-Net miss 10 to 19% of the lip-sync ones ([Results](results.md#indian-face-swaps-and-cloned-voices-indeepfake)).
- The generated-video detectors are below chance on it, DeMamba 0.367 and D3 0.493, as they are near chance on the other face-swap sets.
- FTCN alone took 20 hours of the 24-hour job on 2,100 clips. The DFDC winner was cut off mid-run and seven pairs didn't start, so InDeepFake's last 8 pairs are ordered again.

### 2026-12-17: InDeepFake, and DeMamba and D3 on the face sets

- InDeepFake, Indian YouTube video with face swaps and Indian-language TTS plus Wav2Lip lip-sync, is scored for all ten audio models and 13 video models. The video models are near the ceiling (0.969 to 0.999) and miss only FSGAN's face swaps often (median 21%); lip-sync, the face models' weak spot on FakeAVCeleb, is caught almost entirely here, perhaps partly through the fakes' processing ([Results](results.md#indian-face-swaps-and-cloned-voices-indeepfake)).
- On InDeepFake's audio the post-trained models score 0.989 to 0.999, XLS-R + SLS 0.869 and the classic ASVspoof-trained models 0.52 to 0.70, the same tiers as on the other South Asian speech sets.
- DeMamba and D3 are scored on every face set. Both sit at chance on Celeb-DF v2 and HiDF. On MAVOS-DD Hindi DeMamba (0.689) misses almost none of the talking heads that the face models miss, but about 60% of the face swaps, so the two kinds of detector cover each other ([Results](results.md#faces-and-talking-heads-mavos-dd-hindi)).
- isipol09's GPU fault, which failed every container start from 2026-12-11, cleared by 2026-12-16; the 24-hour job scored 41 of InDeepFake's wave's 55 pairs, and the rest are ordered again.

### 2026-12-05: shortcut probe on MAVOS-DD Hindi's audio

- The trivial-feature probe on the audio of MAVOS-DD Hindi's audio-visual set gives AUC 0.745 overall. Clip length alone separates the talking heads (EchoMimic, MEMO, Sonic, 0.99), and InSwapper's face swaps sit at chance (0.52). HifiFace, Roop and LivePortrait are partly separated by sample rate ([Results](results.md#the-shortcut-probe)).

### 2026-12-04: FakeAVCeleb

- All 36 FakeAVCeleb pairs are scored: all ten audio models, all 23 video models and AVH-Align, LipFD and AVAD. South Asian AUC is in line with the other four ethnic groups, but every video model flags more real South Asian videos as fake than the others' average, as on HiDF. The gap holds for 20 of the 23 video models (median +4 points) ([Results](results.md#face-swaps-lip-sync-and-cloned-voices-fakeavceleb)).
- Wav2Lip lip-sync is what the video models miss most. RealForensics (AUC 0.82) catches every face swap but only 49% of Wav2Lip clips. LipFD (0.76) and AVAD (0.81) catch nearly every Wav2Lip clip but few cloned voices over real video (30% and 52%).
- DeMamba and D3, built for fully generated video, are near chance here (0.65, 0.53). AVAD's South Asian AUC is the lowest of the five groups, within noise at 100 real videos a group.

### 2026-12-01: fully generated video

- Counterfactual-Deepfake-Bench is the first fully generated set: text-to-video talking heads from four generators, with race, gender, age and lighting held as cells. Its quick share puts 1,400 clips against 350 MAVOS-DD Hindi reals. All 23 video models are now scored on it in full ([Results](results.md#fully-generated-video-counterfactual-deepfake-bench)).
- The Indian cell is caught at least as often as the other six for most models, and age band and generator move detection far more. The overall AUC reflects the cross-corpus pairing.
- DeMamba reaches AUC 0.950, the best on the set, though it misses the East and Southeast Asian cells more. D3 scores 0.444, FTCN 0.572, RealForensics 0.609 and LipForensics 0.436. LipForensics catches LTX 2.3 (0.77) and LTX 2.5 (0.65) far more than Wan 2.2 (0.31) and HunyuanVideo (0.23), like the face-crop models.
- On the GenVideo-Val reproductions, DeMamba matches its card (AUC 0.969 against 0.967), while D3 reaches 0.937 against its paper's 0.977, a protocol gap since its parity passed ([Results](results.md#reproductions)).

### 2026-11-27: video models on Celeb-DF v2

- All 21 video models with weights scored Celeb-DF v2's official test list (518 videos, 178 real and 340 fake). GenConViT's run (0.901) was withdrawn: its released weights trained on a random split of Celeb-DF v2, so the guard now refuses the pair. The other 20 are clean.
- All 20 score above chance, from 0.68 (UnivFD) to 0.98 (the DFDC winner), so their score directions are settled and their runs elsewhere are no longer provisional. The DFDC winner's below-chance MAVOS-DD scores (0.32 to 0.42) and the frame detectors' on German are how those models rank those sets, not a flipped adapter.
- SBI, both GenD models, LAA-Net and FakeSTormer reproduce their papers within 0.011, and the six DeepfakeBench detectors with a published per-video figure within 0.02. The temporal models fall short (FTCN by 0.041, RealForensics by 0.056, LipForensics by 0.104) and so does Effort (0.036). All pass parity, so the gap is in the protocol ([Results](results.md#reproductions)).

### 2026-11-26: the audio-visual MAVOS-DD sets

- All 42 video-model pairs on MAVOS-DD Hindi's audio-visual sets are scored. Nearly every model scores below the same model on the video-only set, by 0.008 to 0.083 AUC, because a detector that only looks at faces cannot catch the voice-only fakes these labels add. The models that do best on video lose the most (FTCN 0.77 against 0.85, GenD PE-L 0.72 against 0.80 on the full set).
- The exceptions are GenConViT, about chance either way (0.537), and the DFDC winner (0.39 against 0.37), which sits below chance on every MAVOS-DD set (0.32 to 0.42) while scoring 0.85 on HiDF. RealForensics (0.72 against 0.78) and LipForensics (0.66 against 0.70) again score below their video-only numbers.
- All 20 pairs of the 10 audio models on the same sets are scored. Every audio model scores far below its MAVOS-DD audio-only number, as expected when these labels count face-only fakes as fake. The DF Arena and AntiDeepfake models hold up best (0.77 to 0.82 on the full set, against 0.999 or more on audio alone), and AASIST and AASIST-L fall below chance (0.44 and 0.45). The four post-trained models still flag 61 to 66% of the face-only fakes against 26 to 30% of real videos, so those clips' audio differs from the real ones' in some way MAVOS-DD's labels don't record ([Results](results.md#faces-and-talking-heads-mavos-dd-hindi)).
- With these, every pair runnable on SPARK is scored.

### 2026-11-21: the last quick shares

- Quick shares were filled in for the eight video models scored only on full HiDF and the three audio-visual models scored only on full MAVOS-DD Hindi, including FakeSTormer on HiDF, LipFD and AVAD on MAVOS-DD Hindi, and AVH-Align.
- No finding changes; the point was to complete the quick-share cells in the Results grid.

### 2026-11-13: the language control, parity and the shortcut probe

- MAVOS-DD German joins as a language control for the video drop on Hindi. Every model scores lower on German than on Hindi, so the drop from HiDF to MAVOS-DD is the set's, not Hindi's. All 21 video models with weights now have both German and Hindi's quick share ([Results](results.md#the-language-control-mavos-dd-german)).
- Every adapter now passes parity, 35 of 35. The last ones were AASIST3, XLS-R + SLS, GenD, GenD PE-L, Effort, XLSR-Mamba, LipForensics and HAVIC ([Models](models.md#parity)).
- The shortcut probe ran on all nine cross-corpus audio sets and two same-corpus baselines ([Results](results.md#the-shortcut-probe)).

### 2026-11-08: five more video adapters scored and the generator check

- UnivFD, LipFD, AVAD, LAA-Net and FakeSTormer have adapters, chosen above all for the talking-head and lip-sync focus of LipFD and AVAD, and all pass parity. All eight of their pairs on HiDF and MAVOS-DD Hindi are scored ([Results](results.md#faces-and-talking-heads-mavos-dd-hindi)).
- LAA-Net is the strongest of the five on HiDF. UnivFD, the generic AI-image detector, is the only one of the 21 models scored on both sets to do better on MAVOS-DD than on HiDF.
- The generator-level contamination check of DF Arena and AntiDeepfake is written up: few exact generator matches, and voice-conversion systems found in no training corpus are caught as well as XTTS-v2, so familiarity alone doesn't explain their ceiling ([Results](results.md#generator-level-contamination-check)).

### 2026-10-31: the audio round on SPARK

- IndicSynth Bengali and Urdu are scored for all ten audio models, and the three models without parity split them, XLS-R + SLS best ([Results](results.md#audio-south-asian-speech)). AASIST3, XLS-R + SLS and XLSR-Mamba now have their reproductions ([Results](results.md#reproductions)) and five more South Asian sets each.
- The seven first-round models scored on IndicTTS again matched their 2026-10-12 runs within 0.001, a second cross-machine reproduction after Urdu CSALT.
- The cross-corpus sets are scored: MLAAD Bengali, Hindi and Sinhala, BD-GRF6 and SpeechFake, about 1.1 million SpeechFake clips ([Results](results.md#cross-corpus-audio)). The guard refused 15 MLAAD pairs for the five models trained on it. AASIST3 is the only model clear of chance on BD-GRF6. These sets are cross-corpus, so none of it counts until the team decides after the shortcut probe.
- IndicSynth Hindi followed, which ended the round: every runnable audio pair is scored.

### 2026-10-29: the first full video round

- All 15 video models with weights, Effort among them, were scored on full HiDF and full MAVOS-DD Hindi. MAVOS-DD is far harder than HiDF for every one of them. Re-runs on other GPUs matched the 2026-10-12 round, and Effort agreed with itself across two GPUs within 1e-4.
- Five more video adapters were added and scored on both sets: FTCN, GenConViT (its ED branch), RealForensics, the DFDC winner's seven-model ensemble and AVH-Align. Each matches upstream in upstream's own environment within 1e-5. The temporal models hold up best on MAVOS-DD, and the DFDC winner falls below chance there ([Results](results.md#faces-and-talking-heads-mavos-dd-hindi)).
- Summaries now carry accuracy, balanced accuracy, average precision and TPR at 1% and 5% FPR.

### 2026-10-28: a wider video roster

- Eleven video and audio-visual models join the registry with weights confirmed reachable, none adapted yet ([Models](models.md#why-these-models)): FTCN, RealForensics, AVAD, AVH-Align, GenConViT, the DFDC winner, LipFD, LAA-Net, FakeSTormer, UnivFD, and TALL (blocked, no weights).
- Ten datasets join it ([Datasets](catalog.md#datasets)). Four are South Asian: HAV-DF (Hindi), DeepFakeX (Urdu), ILLUSION (Indic languages) and INDIFACE, all on request. Counterfactual-Deepfake-Bench is open and has an explicit Indian cell. TalkingHeadBench, KoDF, Celeb-DF++, AV-Deepfake1M and DFDC are anchors and contrasts.
- Video comes before audio in the work queue from here on.

### 2026-10-19: running on SPARK

- The DESI lab's SPARK cluster can now score any pair, with one command to order it ([Where to run](spark.md)).
- The first scoring run there repeated AASIST on Urdu CSALT and matched the 2026-10-12 round: same 6,794 items and 19 failures, AUC within 1.2e-5 and EER within 2.0e-4. AASIST-L on the same set matched within 1e-3. XLS-R + SLS ran with no reference, so its number waits on parity.

### 2026-10-12: first zero-shot round

- Four more adapters pass parity, making 17: XLS-R + AASIST, both AntiDeepfake models and SBI.
- New reproductions of XLS-R + AASIST and both AntiDeepfake models, and the first zero-shot round: seven audio models on the five open South Asian sets, three video models on HiDF ([Results](results.md)).
- IndicSynth's evalsets switched to a seeded sample of 5,000 fakes per generator.

### 2026-10-05: the scaffold and the first adapters

- The scaffold covers configs for 13 models and 16 datasets, the contamination guard, metrics and resumable scoring, with the pipeline running end to end on a smoke test ([Getting started](getting_started.md)).
- By the end of the first week there were 25 adapters: AASIST, AASIST-L, DF Arena 500M and 1B, SBI, LipForensics, HAVIC, GenD's PE-L backbone, the XLS-R family, AntiDeepfake, AASIST3 and nine DeepfakeBench detectors. Most pass parity. A pipeline check on two real and two fake items of each open evalset passes for all 195 pairs.
- Full reproductions of AASIST and AASIST-L on ASVspoof 2019 LA eval and both DF Arena models on In-the-Wild ([Results](results.md#reproductions)). The first South Asian runs were AASIST and DF Arena on Urdu CSALT and BanglaFake.
- cuDNN's default TF32 convolutions broke GPU parity, so CUDA runs use full fp32.
- New builders: IndicSynth with IndicSUPERB, the IndicTTS challenge set, BD-GRF6, Bangla voices, HiDF and SpeechFake.

## Next

The scoring is finished, so what's left is agreeing on how to report it:

1. **Settle the evaluation setup** (decision 5), in [`configs/eval/default.yaml`](/configs/eval/default.yaml): due 2026-10-09, still open ([the settings in question](evaluation.md#settings-still-open)). Proposal: adopt the current settings as final, since changing these settings would require rescoring the affected runs.
2. **Settle which cross-corpus audio numbers count** (E5). Proposal: none in the headline, all reported beside [the shortcut probe](results.md#the-shortcut-probe) as diagnostics.
3. **Settle the rule for keeping a data dictionary attribute** (decision 4). The [proposed rule](evaluation.md#metrics) uses AUC only. Decide whether a repeated false-alarm gap should also qualify an attribute, and how large it should be.
4. **Test the remaining gaps** on independent footage with repeated recordings under different lighting and compression. Compare the same people across conditions. For FTCN, compare continuous subpixel stabilization with an equally resampled control and test both real and fake videos.
5. **DF-Platter and ILLUSION**, only if the data arrives by 2027-01-10.

**Fine-tuned baselines** (E6) need a choice of models and training data for [identity-safe splits](evaluation.md#fine-tuning-splits). **[Deeptrace recordings in circulation](evaluation.md#south-asian-recordings-in-circulation)** (E7) need enough authorized, independently verified recordings and genuine controls.

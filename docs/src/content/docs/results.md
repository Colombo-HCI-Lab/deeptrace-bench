---
title: "Results"
description: "What each experiment asked, what the zero-shot runs so far show, and how far to trust each number"
---

## Read this first

- **The grid is the record.** Every run's AUC and EER is in [the grid](https://colombo-hci-lab.github.io/deeptrace-bench/results/#all-runs); the findings explain what the runs show, and the write-ups add breakdowns the grid can't. The [Timeline](progress.md#timeline) dates each round.
- **Zero-shot, with three exceptions.** No model was trained or fine-tuned on these [evalsets](method.md#key-terms), but 19 video detectors are at home on [FF++](#face-swaps-and-reenactment-faceforensics), AVH-Align is at home on [AV-Deepfake1M](#edits-of-a-fraction-of-a-second-av-deepfake1m), and three know most of [MAVOS-DD's generators](#detectors-trained-on-mavos-dds-other-languages).
- **Some numbers are provisional.** The evaluation setup isn't settled ([decision 5](progress.md#next)), so even published numbers can move.
- **A clean contamination check isn't proof the data is new to a model.** It compares datasets, not the generators behind them ([verdicts](evaluation.md#contamination-verdicts)).
- **Not every score direction is settled.** NPR's and AVFF's aren't, so a high score from them may not mean fake, and some detectors passed the [check](method.md#key-terms) only narrowly. [Models](models.md#status) has each one's status.

## Experiments

Each experiment is a set of model and evalset pairs that answers one question. What comes next is in [Timeline](progress.md#next).

| Experiment | Question | Models | Evalsets | Status |
| --- | --- | --- | --- | --- |
| E1: reproductions | Do our adapters reproduce published figures? | the eleven audio models and 26 video models | ASVspoof 2019 LA eval or In-the-Wild for audio, Celeb-DF v2, GenVideo-Val and the FF++ test split for video | done; some pass the direction check only, and NPR and AVFF don't pass it ([Models](models.md#status)) |
| E2: zero-shot audio | Do detectors trained on English spoofing data hold up on South Asian speech? Does multilingual pretraining help? | the eleven audio models | the nineteen same-corpus South Asian audio [test sets](#the-datasets) | done |
| E3: zero-shot video on HiDF | Do accuracy or false alarms on real faces differ by race? | 26 video and four eligible audio-visual models | HiDF | done |
| E4: talking heads on MAVOS-DD Hindi | Do face detectors hold up on Hindi video, including talking heads? Do audio-visual detectors catch what they miss? | the 26 video models, the six audio-visual ones, and the eleven audio models on the audio-visual set | MAVOS-DD Hindi video and audio-visual sets, [results](#faces-and-talking-heads-mavos-dd-hindi) | done |
| E4b: the language control | Is the drop on MAVOS-DD Hindi about Hindi, or about the set's fakes? | the 26 video models, and all 43 detectors on the audio-visual sets | MAVOS-DD German video and audio-visual sets against the Hindi ones (quick shares), [results](#the-language-control-mavos-dd-german) | done |
| E5: cross-corpus audio | Do audio detectors hold up when real and fake clips come from different recordings, and could a trivial classifier tell them apart? | the audio models the guard allows | MLAAD Bengali, Hindi and Sinhala, BD-GRF6, SpeechFake, [results](#cross-corpus-audio) | partly done: scored, but which numbers count is undecided |
| E6: fine-tuned baselines | How much does training on South Asian data help, on [identity-safe splits](evaluation.md#fine-tuning-splits)? | to be chosen | to be chosen | planned |
| E7: South Asian recordings in circulation | How often do detectors flag manipulated and genuine recordings circulating online? | frozen detectors by track | [verified Deeptrace recordings](evaluation.md#south-asian-recordings-in-circulation) | planned, awaiting verified recordings and controls |
| E8: fully generated video | Do detectors catch text-to-video fakes, and miss those made to show Indian faces more, with generator and prompt held fixed? | the 26 video models, among them DeMamba and D3, built for generated video | Counterfactual-Deepfake-Bench (quick share), [results](#fully-generated-video-counterfactual-deepfake-bench) | done |
| E9: face swaps, lip-sync and cloned voices | Does FakeAVCeleb's South Asian group fare worse, for fakes caught or real videos wrongly flagged? | every audio model, the 26 video models and four audio-visual ones (AVH-Align, LipFD, AVAD, AVFF) | FakeAVCeleb quick shares and full video set, [results](#face-swaps-lip-sync-and-cloned-voices-fakeavceleb) | done |
| E10: Indian lip-sync with cloned voices | Do detectors catch face swaps and Wav2Lip lip-sync driven by Indian-language TTS, on Indian YouTube video? | every audio model, the 26 video models and the six audio-visual ones | InDeepFake audio, video and audio-visual quick shares and full video set, [results](#indian-face-swaps-and-cloned-voices-indeepfake) | done |
| E11: Indian faces swapped onto Indian video | Do face detectors hold up when both the source face and the video are Indian? | the 26 video models | INDIFACE, [results](#indian-faces-swapped-onto-indian-video-indiface) | done |
| E12: newer generators, same real videos | How do face detectors do on newer face swaps, reenactment and talking faces made from Celeb-DF v2's videos? | 25 video models, DeMamba and D3 included | Celeb-DF++, [results](#newer-fakes-on-familiar-videos-celeb-df) | done, but the file format gives most fakes away |
| E13: edits of a fraction of a second | Can detectors that score a whole clip find a changed word? | eleven audio, 26 video and six audio-visual models | AV-Deepfake1M (quick shares), [results](#edits-of-a-fraction-of-a-second-av-deepfake1m) | done, but the file format gives the fakes away |
| E14: familiar generators, new language | What does training on the same generators in other languages buy on Hindi? | TALL-Swin, AVFF and MRDF | MAVOS-DD Hindi and German, then every other set, [results](#detectors-trained-on-mavos-dds-other-languages) | done |
| E15: audio in the wild | How well do the same detectors handle clips that circulated online in 2024? | all eleven audio detectors | Deepfake-Eval-2024 audio, [results](#audio-in-the-wild-on-deepfake-eval-2024) | done |
| E16: audio cutoff transfer | Does a false-alarm limit hold on new speech? | all eleven audio detectors | [SEA-Spoof, IndicSynth and Urdu CSALT](#do-audio-cutoffs-travel) | done for compatible archived scores |
| E17: combining audio detectors | Can a combination catch more fakes within the same false-alarm budget? | top three of eleven on development speech | [SEA-Spoof Hindi and Tamil](#does-combining-detectors-help) | done |
| E18: simulated sharing | How often does processing change the decision on the same recording? | AASIST and Xception | [Urdu CSALT and HiDF](#simulated-sharing) | paired pilot complete |

## The datasets

The evalsets detectors were scored on. FF++ is also the training set of most video detectors, so their scores there are home scores, on videos held out of training. The cross-corpus sets take their fakes and their real clips from different recordings, so a detector can score well there by telling the recordings apart. They are scored and recorded, but don't count as results ([the shortcut probe](#the-shortcut-probe)). Licences and access are in [Datasets](catalog.md#datasets).

| Dataset | Type | Role | Language | Real / fake | Fakes made by | Groups |
| ------- | ---- | ---- | -------- | ----------: | ------------- | ------ |
| ASVspoof 2019 LA (eval) | Audio · TTS and voice conversion | Reproduction | English | 7,355 / 63,882 | 13 attack systems (A07 to A19) | attack |
| In-the-Wild | Audio · real-world deepfakes | Reproduction | English | 19,963 / 11,816 | collected from the web | none |
| Deepfake-Eval-2024 | Audio · real-world deepfakes | International reference | Multilingual, language unknown per clip | 1,167 / 813 | collected online | none |
| Urdu CSALT | Audio · TTS | South Asian | Urdu | 3,398 / 3,396 | VITS, Tacotron | generator |
| BanglaFake | Audio · TTS | South Asian | Bengali | 12,796 / 12,796 | VITS | sub-corpus |
| Bangla voices | Audio · TTS, each fake paired with its real twin | South Asian | Bengali | 2,250 / 2,250 | not named | gender |
| IndicTTS challenge | Audio · TTS | South Asian | 16 Indian languages, Nepali among them | 15,558 / 15,544 | not named | language, gender |
| IndicSynth Hindi | Audio · TTS and voice conversion | South Asian | Hindi | 5,059 / 10,000 | XTTS-v2, FreeVC24 | generator, gender |
| IndicSynth Bengali | Audio · TTS and voice conversion | South Asian | Bengali | 4,589 / 15,000 | XTTS-v2, VITS, FreeVC24 | generator, gender |
| IndicSynth Urdu | Audio · TTS and voice conversion | South Asian | Urdu | 5,129 / 10,000 | XTTS-v2, FreeVC24 | generator, gender |
| IndicSynth Punjabi | Audio · TTS and voice conversion | South Asian | Punjabi | 5,121 / 10,000 | XTTS-v2, FreeVC24 | generator, gender |
| IndicSynth Gujarati | Audio · TTS and voice conversion | South Asian | Gujarati | 4,756 / 10,000 | XTTS-v2, FreeVC24 | generator, gender |
| IndicSynth Kannada | Audio · TTS and voice conversion | South Asian | Kannada | 3,587 / 10,000 | XTTS-v2, FreeVC24 | generator, gender |
| IndicSynth Malayalam | Audio · TTS and voice conversion | South Asian | Malayalam | 2,983 / 10,000 | XTTS-v2, FreeVC24 | generator, gender |
| IndicSynth Marathi | Audio · voice conversion | South Asian | Marathi | 4,349 / 5,000 | FreeVC24 | generator, gender |
| IndicSynth Odia | Audio · TTS and voice conversion | South Asian | Odia | 4,816 / 10,000 | XTTS-v2, FreeVC24 | generator, gender |
| IndicSynth Sanskrit | Audio · TTS and voice conversion | South Asian | Sanskrit | 2,720 / 10,000 | XTTS-v2, FreeVC24 | generator, gender |
| IndicSynth Tamil | Audio · TTS and voice conversion | South Asian | Tamil | 4,401 / 10,000 | XTTS-v2, FreeVC24 | generator, gender |
| IndicSynth Telugu | Audio · TTS and voice conversion | South Asian | Telugu | 3,902 / 10,000 | XTTS-v2, FreeVC24 | generator, gender |
| MAVOS-DD Hindi, audio | Audio · voice conversion | South Asian | Hindi | 3,632 / 831 | kNN-VC | generator |
| SEA-Spoof Hindi | Audio · TTS | South Asian | Hindi | 21,248 / 49,923 | GPT-4o-mini-TTS, ElevenLabs, HeyGen, MiniMax, Edge-TTS, FastSpeech, Indic-TTS, VITS-MMS, XTTS-v2 | generator |
| SEA-Spoof Tamil | Audio · TTS | South Asian | Tamil | 13,434 / 36,206 | GPT-4o-mini-TTS, ElevenLabs, HeyGen, MiniMax, Edge-TTS, FastSpeech, Indic-TTS, VITS | generator |
| HiDF | Video · face swap | Race-labelled, not South Asian | n/a | 4,361 / 4,361 | a commercial face-swap tool | race, gender, age |
| MAVOS-DD Hindi, video | Video · face swap, talking heads, reenactment | South Asian | Hindi | 4,463 / 3,050 | InSwapper, HifiFace, Roop, EchoMimic, Sonic, MEMO, LivePortrait | generator |
| MAVOS-DD Hindi, audio-visual | Video and audio · either track changed | South Asian | Hindi | 3,632 / 3,881 | the seven above and kNN-VC | generator |
| MLAAD Bengali | Audio · TTS, real speech from IndicSUPERB | South Asian, cross-corpus | Bengali | 4,589 / 4,000 | four TTS systems (IndicF5, Bark, two VITS voices) | generator |
| MLAAD Hindi | Audio · TTS, real speech from IndicSUPERB | South Asian, cross-corpus | Hindi | 5,059 / 9,000 | nine TTS systems (XTTS-v2, Bark, IndicF5 and six more) | generator |
| MLAAD Sinhala | Audio · TTS, real speech from OpenSLR | South Asian, cross-corpus | Sinhala | 11,550 / 1,000 | Edge-TTS | generator |
| BD-GRF6 | Audio · not stated | South Asian, cross-corpus | Bengali | 6,783 / 6,783 | not stated | gender, third gender included |
| SpeechFake Bengali | Audio · TTS, real speech from IndicSUPERB | South Asian, cross-corpus | Bengali | 4,589 / 20,000 | Edge-TTS | generator |
| SpeechFake Hindi | Audio · TTS and voice conversion, real speech from its own Common Voice | South Asian, cross-corpus | Hindi | 4,630 / 30,015 | Edge-TTS, SeedVC | generator |
| SpeechFake Malayalam | Audio · TTS, real speech from IndicSUPERB | South Asian, cross-corpus | Malayalam | 2,983 / 3,726 | Edge-TTS | generator |
| SpeechFake Marathi | Audio · TTS, real speech from IndicSUPERB | South Asian, cross-corpus | Marathi | 4,349 / 20,000 | Edge-TTS | generator |
| SpeechFake Tamil | Audio · TTS, real speech from IndicSUPERB | South Asian, cross-corpus | Tamil | 4,401 / 20,000 | Edge-TTS | generator |
| MAVOS-DD German, video (quick share) | Video · face swap, talking heads, reenactment | Language control, not South Asian | German | 800 / 1,901 | the same generators as the Hindi subset | generator |
| MAVOS-DD German, audio-visual (quick share) | Video and audio · either track changed | Language control, not South Asian | German | 300 / 2,401 | the seven above, kNN-VC and FreeVC | generator |
| FakeAVCeleb (quick share) | Video and audio · face swap, lip-sync, cloned voices | Race-labelled, South Asian one of five groups | English | 1,000 / 1,000 on each track | FaceSwap, FSGAN, Wav2Lip, RTVC | ethnicity, gender, method |
| INDIFACE | Video · face swap | South Asian | n/a | 116 / 1,836 | SimSwap, Ghost | method |
| FF++ (test split, c23) | Video · face swap and reenactment | Reproduction | n/a | 140 / 700 | Deepfakes, Face2Face, FaceShifter, FaceSwap, NeuralTextures | method |
| Celeb-DF++ (test list) | Video · face swap, reenactment, talking faces | Reproduction | n/a | 178 / 5,240 | 21 newer methods and Celeb-DF v2's own | method |
| AV-Deepfake1M (quick share) | Video and audio · lip-sync and voice edits | Reproduction | English | 1,000 / 1,000 on each track, 500 / 1,500 on both | short edits of either track or both | which track was edited |

IndicSynth's fakes are a seeded sample of 5,000 per generator (from 205,938 in Hindi), since all of them would outnumber the real clips about 40 to 1 and cost about a day of GPU time per large model without changing AUC or EER.

MAVOS-DD's labels follow the track they judge. The video set counts the kNN-VC clips, whose video is untouched, as real; the audio-visual set counts them as fake; and the audio set scores only real and kNN-VC clips, the only ones whose audio label is settled so far. Video models are scored on the audio-visual set too, to measure what a frames-only detector misses when voice-only fakes count.

## Insights

1. **Similar rankings can hide differences in false alarms.** On [HiDF](#video-hidf), GenD flagged 28% of genuine clips in the Indian group and 6% to 13% in each other group. On the [full FakeAVCeleb video set](#face-swaps-lip-sync-and-cloned-voices-fakeavceleb), 21 of 24 face detectors flagged genuine South Asian clips more often than the average for the other four groups. The datasets share 392 original videos, which limits the independence of these comparisons.
2. **The multilingual AntiDeepfake model ranked clips better on three speech tests.** MMS-300M outperformed w2v2 small on IndicTTS, BanglaFake and Urdu CSALT. The two models share post-training data but differ in size and pretraining. MMS-300M shares data sources with IndicTTS and BanglaFake. These comparisons cannot isolate the effect of language coverage.
3. **AASIST reversed its ranking on Bangla voices.** It almost always ranked fake clips higher on ASVspoof. On Bangla voices, it usually ranked genuine clips higher. Recording conditions and synthesis methods also vary across these sets. The [shortcut probe](#the-shortcut-probe) shows that recording cues are available, but cannot tell us which cues AASIST used.
4. **Language matters most for the detectors trained on ASVspoof.** Across the 16 IndicTTS languages, XLS-R + AASIST runs from 0.49 (Gujarati) to 0.86 (English, its training language), Nes2Net-X from 0.72 (Manipuri) to 0.96 (English) and AASIST from 0.23 to 0.52, while MMS-300M stays at 0.996 or above ([table](#language-matters-most-for-the-models-trained-on-asvspoof)). Under [decision 4's proposed rule](evaluation.md#metrics), language counts for the classic pair only.
5. **Voice conversion is the classic detectors' blind spot.** On IndicSynth Hindi, at the overall EER threshold, XLS-R + AASIST misses 46% of FreeVC24 voice conversions but 3% of XTTS-v2 clips, Nes2Net-X 39% against 1%, and AASIST 92% against 27%. The post-trained detectors miss at most 5% of either.
6. **Most speech tests leave little room to distinguish the leading models.** MMS-300M and both DF Arena models reached at least 0.978 AUC on 17 of the 19 same-corpus South Asian speech tests. [SEA-Spoof Hindi and Tamil](#sea-spoof-commercial-voices-get-past-the-top-detectors) were harder. The [shortcut probe](#the-shortcut-probe) covers those 19 tests plus the audio from three video collections.
7. **A high AUC can still leave many missed fakes.** AUC summarizes rankings across thresholds. If false alarms must stay below a given limit, compare the [share of fakes caught at that limit](evaluation.md#metrics).
8. **DF Arena 1B missed most fakes on Deepfake-Eval-2024.** With at most 5% false alarms, it caught 99.7% of fakes on In-the-Wild and 39.5% on [Deepfake-Eval-2024](#audio-in-the-wild-on-deepfake-eval-2024). We chose the threshold separately on each set. Neither figure tells us how one fixed threshold would perform on new recordings.
9. **A 5% false-alarm limit can turn into 22%.** On genuine Hindi evaluation clips, DF Arena 1B flagged 3.52% with a cutoff set on Hindi validation speech and 22.36% with one [set on Tamil](#do-audio-cutoffs-travel).
10. **Averaging helped more in Tamil.** At the 5% budget, the [mean of three standardized scores](#does-combining-detectors-help) caught 277 more Tamil fakes and 109 more Hindi fakes than the leading single detector. False alarms rose in Tamil and fell in Hindi.
11. **A small net change can hide many reversed decisions.** In the [sharing pilot](#simulated-sharing), adding noise at 10 dB and encoding speech changed 61 of 119 decisions on synthetic Urdu clips. AASIST caught 26 previously missed fakes and missed 35 it had caught.

## Reproductions

| Model                   | Evalset               | EER (95% interval)    | AUC    | Published               |
| ----------------------- | --------------------- | --------------------- | -----: | ----------------------- |
| AASIST                  | ASVspoof 2019 LA eval | 1.58% (1.41 to 1.75)  | 0.999  | 0.83% (paper)           |
| AASIST-L                | ASVspoof 2019 LA eval | 1.49% (1.32 to 1.66)  | 0.999  | 0.99% (paper)           |
| XLS-R + AASIST          | ASVspoof 2019 LA eval | 0.30% (0.26 to 0.34)  | 0.9999 | trained on its train split |
| XLS-R + AASIST          | In-the-Wild           | 10.8% (10.4 to 11.2)  | 0.961  | about 10.5% (later papers) |
| DF Arena 500M           | In-the-Wild           | 1.51% (1.35 to 1.66)  | 0.999  | 1.76% (model card)      |
| DF Arena 1B             | In-the-Wild           | 0.67% (0.58 to 0.77)  | 0.999  | 0.91% (model card)      |
| AntiDeepfake w2v2 small | In-the-Wild           | 4.23% (3.97 to 4.47)  | 0.993  | 4.24% (model card)      |
| AntiDeepfake MMS-300M   | In-the-Wild           | 4.29% (4.04 to 4.54)  | 0.991  | 2.90% (model card)      |
| XLS-R + SLS             | ASVspoof 2019 LA eval | 0.23% (0.16 to 0.27)  | 1.000  | trained on its train split |
| XLS-R + SLS             | In-the-Wild           | 6.73% (6.45 to 7.02)  | 0.981  | 7.46% (paper)           |
| XLSR-Mamba              | ASVspoof 2019 LA eval | 0.79% (0.69 to 0.88)  | 0.9998 | trained on its train split |
| XLSR-Mamba              | In-the-Wild           | 6.29% (5.98 to 6.55)  | 0.981  | 6.71% (paper)           |
| AASIST3                 | ASVspoof 2019 LA eval | 9.47% (9.21 to 9.75)  | 0.968  | weights aren't the paper's |
| AASIST3                 | In-the-Wild           | 30.8% (30.3 to 31.3)  | 0.766  | 28 to 32% (Speech DF Arena) |
| Nes2Net-X               | ASVspoof 2019 LA eval | 0.12% (0.08 to 0.17)  | 1.0000 | trained on its train split |
| Nes2Net-X               | In-the-Wild           | 7.34% (7.05 to 7.62)  | 0.974  | 5.52% (repo README) |

Every score direction here is settled. XLS-R + SLS and XLSR-Mamba land slightly better than their papers on In-the-Wild, and AASIST3's released weights match what the Speech DF Arena measured for them. Nes2Net-X falls short of its README, which scores whole utterances where the harness averages four-second windows. The gaps to the published figures come from protocol differences, explained per model in [Models](models.md#per-model).

Reruns on other machines matched: seven audio models on Urdu CSALT and IndicTTS within 0.001, GenD, SBI and Xception on HiDF, and Effort on MAVOS-DD across two GPUs within 1e-4.

### Video: Celeb-DF v2

Celeb-DF v2's official test list, 518 videos (178 real, 340 fake), scored zero-shot. Our AUC is per video, each video's frame scores averaged. The published figures are per video unless marked frame-level; "video-level" ones for the DeepfakeBench detectors are those Effort's paper collects (Table 1), and the frame-level ones are DeepfakeBench's own.

| Model           | AUC (95% interval)     | EER   | Published                                   |
| --------------- | ---------------------- | ----: | ------------------------------------------- |
| DFDC winner     | 0.977 (0.964 to 0.987) | 6.7%  | none; trained on DFDC only                  |
| GenD (PE L/14)  | 0.958 (0.939 to 0.973) | 10.7% | 0.958 (paper, Table 2; 0.950 in Table 4)    |
| GenD (CLIP L/14)| 0.955 (0.937 to 0.970) | 11.8% | 0.960 (paper, Table 2; 0.946 in Table 4)    |
| Forensics Adapter | 0.953 (0.936 to 0.969) | 10.9% | 0.957 (repo README) |
| LAA-Net         | 0.943 (0.922 to 0.961) | 12.6% | 0.954 (paper)                               |
| SBI             | 0.930 (0.907 to 0.950) | 15.2% | 0.932 (paper)                               |
| FakeSTormer     | 0.923 (0.898 to 0.945) | 15.6% | 0.924 to 0.928 (paper)                      |
| Effort          | 0.920 (0.896 to 0.942) | 16.2% | 0.956 (paper); 0.885 rerun upstream (#19)   |
| SRM             | 0.837 (0.802 to 0.872) | 23.6% | 0.840; 0.755 frame-level                    |
| UCF             | 0.832 (0.796 to 0.864) | 26.4% | 0.837; 0.753 frame-level                    |
| FTCN            | 0.828 (0.791 to 0.864) | 26.8% | 0.869 (paper)                               |
| Xception        | 0.822 (0.785 to 0.858) | 24.7% | 0.737 frame-level                           |
| EfficientNet-B4 | 0.818 (0.780 to 0.855) | 26.4% | 0.749 frame-level                           |
| CORE            | 0.818 (0.778 to 0.854) | 23.6% | 0.809; 0.743 frame-level                    |
| RECCE           | 0.814 (0.774 to 0.851) | 28.1% | 0.823; 0.732 frame-level                    |
| RealForensics   | 0.813 (0.771 to 0.849) | 25.3% | 0.869 (paper)                               |
| F3Net           | 0.806 (0.766 to 0.844) | 25.8% | 0.789; 0.735 frame-level                    |
| SPSL            | 0.801 (0.760 to 0.838) | 27.9% | 0.799; 0.765 frame-level                    |
| FFD             | 0.750 (0.704 to 0.793) | 32.0% | 0.744 frame-level                           |
| LipForensics    | 0.720 (0.674 to 0.768) | 34.3% | 0.824 (paper)                               |

- **All of them, and UnivFD (0.683), score above chance,** so their score directions are settled and their other runs count as results, not provisional ones.
- **The frame models reproduce.** SBI, both GenD models, Forensics Adapter, LAA-Net and FakeSTormer land within 0.011 of their papers, and the six DeepfakeBench detectors with a per-video figure within 0.02. Xception, EfficientNet-B4 and FFD have only frame-level figures, which per-video averaging should beat, and does.
- **The temporal models and Effort fall short.** FTCN is 0.041 below its paper, RealForensics 0.056 and LipForensics 0.104. All three match their upstream code, so the gap is in the protocol (frame and clip sampling, face or mouth cropping), which part is unchecked. Effort's 0.920 sits between its paper's 0.956 and the 0.885 others report rerunning upstream's checkpoint.
- **The generated-video detectors are at chance here,** DeMamba 0.510 and D3 0.524, as expected of models that read whole frames for generation traces rather than face crops for blending. Their score directions are settled on GenVideo-Val instead ([Reproductions](#reproductions)).
- **GenConViT is left out.** Its released weights trained on a random split of Celeb-DF v2, so its 0.901 was withdrawn and the contamination guard refuses the pair. GenVideo-Val provides a separate score direction check.

### Video: GenVideo-Val

All of GenVideo-Val (10,000 MSR-VTT reals, 8,584 fakes from ten text-to-video generators), scored by the two detectors built for generated video, on whole frames.

| Model   | AUC   | EER (95% interval)   | Published              |
| ------- | ----: | -------------------- | ---------------------- |
| DeMamba | 0.969 | 8.75% (8.38 to 9.20) | AUC 0.967 (model card) |
| D3      | 0.937 | 13.3% (12.9 to 13.8) | mean AUC 0.977 (paper) |

- **DeMamba reproduces.** The GenVideo-100K checkpoint matches its card (AP 0.965 against 0.963), so both score directions are settled.
- **D3 lands four points under its paper**, though its adapter matches upstream to 6e-6. The paper averages per-generator AUCs over at most 1,000 reals and extracts JPEG frames from a random start; this run pools all 10,000 reals and reads frames from 0 s. Which difference makes the gap isn't tested.
- **Face detectors cover only 54% of the set.** For 21 of the 24 detectors that use face crops, preprocessing found no usable face in 3,423 of 10,000 real clips (34.2%) and 5,193 of 8,584 generated clips (60.5%). AUC and EER cover just the 9,968 clips with scores. GenD (PE L/14) ranks first by AUC among those 21 detectors. The different coverage by class limits comparisons with the whole-frame results above.
- **FTCN, LipForensics and RealForensics cover less still.** They need more frames with a face: at least 16 for FTCN and 25 for the other two, against 8 for the rest. FTCN scores 8,841 clips and none from HotShot. LipForensics and RealForensics each score 6,676 (4,886 real, 1,790 generated) and none from Crafter, HotShot or MorphStudio, so their AUCs don't compare with the other detectors' here.
- **LAA-Net’s miss rate varies by generator.** At its overall equal-error threshold, LAA-Net missed 156 of 257 scored Show_1 clips (61%) and 83 of 304 scored MoonValley clips (27%). Face detection excluded 443 and 322 clips respectively from the original 700 per generator.
- **GenConViT passes the score direction check.** Its AUC on clips with usable faces is just above chance (0.523, 95% interval 0.509 to 0.536). This establishes which way its scores point. Training overlap still prevents a reproduction on Celeb-DF v2.

## Audio: South Asian speech

### Language matters most for the models trained on ASVspoof

AUC by language on the IndicTTS challenge set.

| Language   | AASIST | XLS-R + AASIST | Nes2Net-X | AntiDeepfake w2v2 small | AntiDeepfake MMS-300M | DF Arena 1B |
| ---------- | -----: | -------------: | --------: | ----------------------: | --------------------: | ----------: |
| Assamese   | 0.293  | 0.581          | 0.936     | 0.922                   | 0.996                 | 0.993       |
| Bengali    | 0.234  | 0.596          | 0.909     | 0.954                   | 0.999                 | 0.997       |
| Bodo       | 0.433  | 0.572          | 0.910     | 0.956                   | 1.000                 | 0.990       |
| Dogri      | 0.371  | 0.520          | 0.894     | 0.983                   | 1.000                 | 0.999       |
| English    | 0.453  | 0.861          | 0.961     | 0.960                   | 1.000                 | 0.999       |
| Gujarati   | 0.390  | 0.493          | 0.823     | 0.927                   | 1.000                 | 1.000       |
| Hindi      | 0.456  | 0.617          | 0.925     | 0.993                   | 1.000                 | 1.000       |
| Kannada    | 0.301  | 0.598          | 0.956     | 0.966                   | 1.000                 | 0.993       |
| Malayalam  | 0.444  | 0.541          | 0.863     | 0.962                   | 1.000                 | 0.996       |
| Manipuri   | 0.523  | 0.543          | 0.721     | 0.950                   | 0.999                 | 0.989       |
| Marathi    | 0.315  | 0.606          | 0.927     | 0.963                   | 1.000                 | 0.990       |
| Nepali     | 0.442  | 0.641          | 0.955     | 0.926                   | 0.999                 | 0.991       |
| Odia       | 0.452  | 0.699          | 0.914     | 0.881                   | 1.000                 | 0.999       |
| Sanskrit   | 0.246  | 0.684          | 0.944     | 0.955                   | 0.999                 | 0.994       |
| Tamil      | 0.297  | 0.686          | 0.947     | 0.928                   | 0.999                 | 0.996       |
| Telugu     | 0.388  | 0.680          | 0.955     | 0.935                   | 1.000                 | 0.999       |

- **The spread mostly follows the training data.** From its lowest language to its highest, AUC moves by 0.24 (Nes2Net-X) to 0.37 (AASIST-L and XLS-R + AASIST) for five of the six detectors trained on ASVspoof 2019, and by 0.10 for XLS-R + SLS. It moves by at most 0.03 for MMS-300M and both DF Arena models, 0.11 for w2v2 small and 0.59 for AASIST3 (0.07 in Nepali, 0.66 in Gujarati).
- **One threshold splits the languages more than AUC shows.** At their overall equal-error thresholds XLS-R + AASIST, XLS-R + SLS and Nes2Net-X miss 98 to 100% of the Gujarati fakes and flag at most 3% of the real clips, yet flag 34 to 86% of the real Tamil ones. MMS-300M flags at most 10% of any language's real clips.

### Training data sorts the audio detectors into tiers

Training data matters more than model size.

- **Trained on ASVspoof 2019 LA only,** AASIST and AASIST-L fall below chance on 15 of the nineteen same-corpus South Asian sets. The other four are Urdu CSALT (0.86), MAVOS-DD's Hindi voice conversions (0.64) and SEA-Spoof (0.57 to 0.66). AASIST-L, at 85K parameters, stays within 0.06 of AASIST on all nineteen.
- **A bigger backbone with the same training helps, but unevenly.** XLS-R + AASIST (300M, multilingual) scores 0.80 on Urdu and 0.83 on IndicSynth Hindi, but 0.467 on BanglaFake and 0.389 on Bangla voices, where XLSR-Mamba is confidently backwards (0.18).
- **The four XLS-R models keep nearly the same order everywhere.** They share a front end and training data. XLS-R + SLS is first of the four on all nineteen sets (0.67 on Bangla voices to 0.99 on MAVOS-DD's Hindi audio) and Nes2Net-X is second on 17 (0.53 to 0.99). They differ in back end, but also perhaps in augmentation and choice of checkpoint, so what sets the order isn't settled. The mean AUC is 0.89 for XLS-R + SLS, 0.83 for Nes2Net-X and 0.72 for XLS-R + AASIST and XLSR-Mamba.
- **AASIST3 follows its own pattern.** It scores 0.98 on Bangla voices but 0.30 on IndicTTS.
- **Post-trained on large multilingual collections of real and fake speech,** AntiDeepfake w2v2 small, a third of XLS-R's size, scores 0.955 and 1.000 on BanglaFake and Bangla voices.
- **Past a point, bigger doesn't help.** DF Arena 1B beats 500M on IndicTTS (0.988 against 0.978) and loses on Bangla voices (0.993 against 0.998).
- **Gender shifts the older detectors, not the post-trained ones.** Three corpora label it: IndicSynth, Bangla voices and IndicTTS. The four post-trained models' AUCs for women and men stay within 0.01 on all of them. Nes2Net-X scores lower for women on Bangla voices (0.39 against 0.66) and in all twelve IndicSynth languages, from 0.01 (Malayalam, inside the intervals) to 0.27 (Marathi, 0.59 against 0.86), but 0.05 higher on IndicTTS. XLSR-Mamba has a similar gap on Marathi (0.25), and XLS-R + AASIST scores 0.29 for women and 0.48 for men on Bangla voices. Why isn't checked.
- **Urdu CSALT is the odd one out, a warning about dataset artefacts.** The AASIST pair scores 0.86 there, 0.17 to 0.44 on the IndicSynth, BanglaFake and IndicTTS sets and about 0.05 on Bangla voices. IndicSynth's Urdu gets 0.34, so the gap comes from the corpus, not the language. The [shortcut probe](#the-shortcut-probe) agrees: loudness alone separates Urdu CSALT's real clips from its fakes at 0.935.

### IndicSynth Bengali, Urdu and Punjabi repeat the Hindi picture

The ASVspoof-only AASIST pair is confidently backwards on Bengali (0.21 and 0.23) and Urdu (0.34 for both); XLS-R + AASIST is in between (0.65 and 0.78); every post-trained model scores 0.995 or more. Of the rest, XLS-R + SLS does best (0.80 and 0.94), and Nes2Net-X scores 0.77 and 0.88.

Punjabi, scored on 2026-12-24, lands in the same place. The four post-trained models score 0.996 or more, XLS-R + SLS 0.930, Nes2Net-X 0.873, AASIST3, XLS-R + AASIST and XLSR-Mamba 0.73 to 0.77, and the AASIST pair is backwards (0.31 and 0.33). At their equal-error thresholds the four XLS-R models trained on ASVspoof miss 27 to 57% of the FreeVC24 voice conversions and 1 to 8% of the XTTS-v2 clips. AASIST3 does the reverse (3% and 64%). This is the only labelled Punjabi speech here, and like the other IndicSynth sets it is read speech.

### IndicSynth in eight more languages: the tiers hold

Scored on 2026-12-25, these complete IndicSynth's twelve languages. AUC:

| Model | Gujarati | Kannada | Malayalam | Marathi | Odia | Sanskrit | Tamil | Telugu |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AASIST | 0.285 | 0.391 | 0.322 | 0.229 | 0.337 | 0.441 | 0.288 | 0.423 |
| AASIST-L | 0.295 | 0.347 | 0.308 | 0.174 | 0.295 | 0.395 | 0.278 | 0.373 |
| XLS-R + AASIST | 0.787 | 0.798 | 0.793 | 0.671 | 0.737 | 0.816 | 0.726 | 0.782 |
| XLSR-Mamba | 0.828 | 0.786 | 0.771 | 0.614 | 0.723 | 0.793 | 0.771 | 0.737 |
| Nes2Net-X | 0.928 | 0.873 | 0.861 | 0.750 | 0.803 | 0.899 | 0.882 | 0.847 |
| XLS-R + SLS | 0.965 | 0.948 | 0.935 | 0.902 | 0.880 | 0.962 | 0.933 | 0.927 |
| AASIST3 | 0.758 | 0.802 | 0.777 | 0.980 | 0.746 | 0.812 | 0.756 | 0.804 |
| AntiDeepfake w2v2 small | 0.990 | 0.995 | 0.999 | 1.000 | 0.996 | 0.998 | 0.994 | 0.995 |
| AntiDeepfake MMS-300M | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| DF Arena 500M | 0.997 | 1.000 | 1.000 | 0.997 | 0.998 | 1.000 | 0.999 | 0.999 |
| DF Arena 1B | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

- **The order barely changes with the language.** The four post-trained models score 0.990 or more in all eight, and the AASIST pair is backwards in all eight.
- **Voice conversion is still the gap.** At their equal-error thresholds the four XLS-R models trained on ASVspoof miss 17 to 65% of the FreeVC24 clips and at most 13% of the XTTS-v2 ones. AASIST3 does the reverse: at most 7% and 51 to 65%.
- **Marathi isn't comparable with the rest.** All its fakes are FreeVC24, so most of the models that miss voice conversion score lowest there and AASIST3 scores highest.
- **Near-perfect scores don't mean solved.** The fakes are louder than the real clips in every language ([shortcut probe](#the-shortcut-probe)), and SEA-Spoof's commercial voices [get past the same models](#sea-spoof-commercial-voices-get-past-the-top-detectors).

### Nes2Net-X lands with the other XLS-R models

Nes2Net-X shares its front end and its training data with XLS-R + AASIST, XLS-R + SLS and XLSR-Mamba. On the nineteen same-corpus South Asian sets it scores 0.53 (Bangla voices) to 0.99 (MAVOS-DD Hindi), behind XLS-R + SLS on every one and second of the four on 17. So the four differ within their tier but don't leave it: none reaches a post-trained model on any of these sets, except XLS-R + SLS, which edges past w2v2 small on IndicTTS (0.900 against 0.895). That fits [the tiers above](#training-data-sorts-the-audio-detectors-into-tiers).

### Bengali is lowest on IndicSynth, mostly because of VITS

IndicSynth's Bengali fakes use VITS as well as the XTTS-v2 and FreeVC24 of its Hindi and Urdu sets. On the two shared generators alone (from the [archived](store_layout.md#archive) per-item scores), the ASVspoof-only AASIST pair still does worst on Bengali: AASIST 0.25 against 0.34 (Urdu) and 0.39 (Hindi), AASIST-L 0.29 against 0.34 and 0.39. The multilingual models barely differ: XLS-R + AASIST 0.75 against 0.78 and 0.83, Nes2Net-X 0.88 on all three, XLSR-Mamba 0.78 against 0.79, AASIST3 0.79 against 0.78, XLS-R + SLS 0.95 against 0.94 (Urdu). The four XLS-R models' low Bengali totals come from VITS, where they score 0.41 to 0.54. AASIST3 scores the same on VITS (0.78) as on the other two.

### VITS is the hard generator in the Bengali and Urdu sets

So the Bengali sets may look hard as much for their generators as their language. In Urdu CSALT, XLS-R + AASIST scores 0.70 on VITS against 0.91 on Tacotron, XLSR-Mamba 0.47 against 0.92 and Nes2Net-X 0.63 against 0.94. BanglaFake is all VITS and MLAAD Bengali half. On the same-corpus sets, XLS-R + AASIST scores 0.39 to 0.65 in Bengali (three sets) and 0.71 to 0.89 in Hindi and Urdu (five); Nes2Net-X scores 0.53 to 0.80 and 0.76 to 0.99. Generator and language may both feed that gap. SEA-Spoof is different: there Nes2Net-X misses 40 to 64% of the VITS clips but over 90% of [MiniMax's](#sea-spoof-commercial-voices-get-past-the-top-detectors).

### MAVOS-DD's audio is easy for the post-trained models

AntiDeepfake and DF Arena separate MAVOS-DD's Hindi voice conversions almost perfectly. XLS-R + SLS (0.994), Nes2Net-X (0.990) and XLSR-Mamba (0.976) come close, while the ASVspoof-only AASIST pair stays near 0.64. This is [insight 6](#insights)'s ceiling again.

### SEA-Spoof: commercial voices get past the top detectors

SEA-Spoof is the first same-corpus South Asian speech set that isn't near the ceiling for the strongest detectors. AntiDeepfake MMS-300M leads in both languages (0.972 in Hindi, 0.973 in Tamil), and DF Arena 500M drops to 0.883 and 0.925. What separates them is who made the voice. The table gives the share of each commercial service's clips missed at the model's overall equal-error threshold, Hindi first, then Tamil.

| Model | ElevenLabs | HeyGen | MiniMax | GPT-4o-mini-TTS |
| --- | ---: | ---: | ---: | ---: |
| AntiDeepfake MMS-300M | 35% / 33% | 8% / 38% | 0% / 0% | 0% / 0% |
| AntiDeepfake w2v2 small | 60% / 41% | 37% / 42% | 7% / 5% | 1% / 0% |
| DF Arena 1B | 39% / 15% | 50% / 16% | 60% / 57% | 0% / 0% |
| DF Arena 500M | 47% / 33% | 64% / 37% | 66% / 65% | 0% / 0% |

- **Three commercial services are the hard part.** Across these four models the median miss rate on ElevenLabs, HeyGen and MiniMax is 43% in Hindi and 35% in Tamil, against 2% and under 1% on the set's other generators. GPT-4o-mini-TTS is the exception: they miss at most 1% of it. Why isn't tested.
- **No single model covers all three.** Both AntiDeepfake models catch at least 92% of MiniMax's clips, where both DF Arena models miss more than half, yet MMS-300M still misses a third of ElevenLabs'.
- **The older detectors trail, as on the other sets.** XLS-R + SLS scores 0.833 and 0.860, Nes2Net-X, XLSR-Mamba, XLS-R + AASIST and AASIST3 0.61 to 0.77, and the ASVspoof-only AASIST pair 0.57 to 0.66. Nes2Net-X misses 90% (Hindi) and 93% (Tamil) of MiniMax's clips. XLS-R + AASIST misses 98 to 99% of Hindi Edge-TTS clips but 6 to 28% of the Tamil ones, and Nes2Net-X 52 to 57% against under 1%.
- **Read the scores with two cautions.** SEA-Spoof's real speech comes partly from Common Voice, which is in the pretraining data of eight of the eleven models (all but w2v2 small and the AASIST pair), so theirs may be flattered. The runs also pool the set's training, validation and evaluation splits, so they don't compare with figures reported on its evaluation split alone.

### Do audio cutoffs travel?

**The direction matters.** At a 5% calibration limit, seven of eleven detectors exceeded that rate going from Tamil to Hindi on SEA-Spoof. Three exceeded it going from Hindi to Tamil. Even within a language the limit can slip. Five exceeded it on Hindi and six on Tamil. These counts describe observed rates, including small fluctuations around 5%.

For DF Arena 1B, applying the Tamil cutoff to Hindi increased both false alarms and detection. Applying the Hindi cutoff to Tamil reduced both. Each row below uses the same evaluation clips as its same-language control.

| Calibration → evaluation | False alarms at 1% budget | Fakes caught | False alarms at 5% budget | Fakes caught |
| --- | ---: | ---: | ---: | ---: |
| Hindi → Hindi | 0.67% | 59.19% | 3.52% | 70.06% |
| Tamil → Hindi | 8.57% | 77.18% | 22.36% | 88.93% |
| Tamil → Tamil | 1.39% | 76.36% | 3.68% | 86.52% |
| Hindi → Tamil | 0.27% | 61.68% | 0.69% | 70.18% |

At 5%, AntiDeepfake MMS-300M stayed below the limit in all four comparisons, detecting 87.6% to 89.4% of fakes. AntiDeepfake w2v2 small flagged 38.96% of genuine Hindi clips with its Tamil cutoff. The 1% and 5% columns refer to the limit on genuine validation speech. We used no training clips and never adjusted a cutoff on the evaluation clips.

**Changing collections within Hindi was enough.** Set the 5% cutoff on Kathbath Hindi and all eight available detectors exceeded it on SEA-Spoof Hindi (12.1% to 64.1%). Reverse the collections and all eight stayed below 1.1%. DF Arena 1B flagged 1,623 of 2,531 genuine clips in the first direction (64.1%, pointwise 95% interval 59.0% to 69.4%) and 0 of 3,130 in reverse. It caught 97.5% and 89.7% of fakes respectively. Zero observed errors do not establish a zero risk.

The [full matrices](/results/audio_cutoff_transfer.csv) give counts, failures and pointwise 95% intervals for both rates. The [protocol](evaluation.md#transferring-audio-cutoffs) explains ties, speaker overlap and how the intervals account for estimating the cutoff. Compare with the [speech grid](#grid-speech), where each pooled set supplies its own threshold. AASIST3, XLSR-Mamba and XLS-R + SLS lack archived IndicSynth Hindi scores, so we omit comparisons using that set for those detectors.

These exploratory results cannot isolate a language effect. SEA-Spoof mixes Common Voice and Indic-TTS recordings, and eight detectors have Common Voice pretraining overlap. IndicSynth uses read Kathbath speech. All twelve languages include FreeVC24, all except Marathi include XTTS-v2, and only Bengali includes VITS. Urdu CSALT uses VITS and Tacotron. Recording conditions affect the genuine scores that set the cutoff, while the generator mix changes which fakes it catches. The [shortcut probe](#the-shortcut-probe) shows how well simple recording features alone can separate some of these sets.

### Does combining detectors help?

**Averaging caught more fakes within both budgets on SEA-Spoof.** At the 5% budget the mean recovered 290 Tamil fakes that the best single detector missed and lost 13 that it caught. It also flagged nine more genuine recordings. In Hindi it recovered 133, lost 24 and flagged eight fewer genuine recordings. At 1% the small Hindi gain was uncertain. Voting exceeded both Tamil budgets, by one genuine clip at 5%.

AntiDeepfake MMS-300M led the [development ranking](/results/audio_combination_selection.csv) in all four comparisons. We combined it with AntiDeepfake w2v2 small and DF Arena 1B. Each rule had its own [cutoff set on genuine validation recordings](evaluation.md#combining-audio-detectors). The same budget can yield different false-alarm rates on new recordings.

| Language and budget | Rule | False alarms | Fakes caught | Recovered / newly missed | Detection change in points (95% interval) |
| --- | --- | ---: | ---: | ---: | ---: |
| Hindi 1% | Single | 16 (0.63%) | 4,670 (83.66%) | baseline | baseline |
| Hindi 1% | Vote | 16 (0.63%) | 4,401 (78.84%) | 307 / 576 | −4.82 (−9.30 to −0.59) |
| Hindi 1% | Mean | 14 (0.55%) | 4,685 (83.93%) | 40 / 25 | +0.27 (−0.04 to +0.63) |
| Hindi 5% | Single | 112 (4.43%) | 4,988 (89.36%) | baseline | baseline |
| Hindi 5% | Vote | 108 (4.27%) | 5,059 (90.63%) | 251 / 180 | +1.27 (−0.76 to +3.24) |
| Hindi 5% | Mean | 104 (4.11%) | 5,097 (91.31%) | 133 / 24 | +1.95 (+1.44 to +2.56) |
| Tamil 1% | Single | 12 (0.64%) | 3,368 (81.33%) | baseline | baseline |
| Tamil 1% | Vote | 27 (1.44%) | 3,657 (88.31%) | 356 / 67 | +6.98 (+3.49 to +11.11) |
| Tamil 1% | Mean | 13 (0.69%) | 3,539 (85.46%) | 178 / 7 | +4.13 (+2.91 to +5.52) |
| Tamil 5% | Single | 66 (3.52%) | 3,628 (87.61%) | baseline | baseline |
| Tamil 5% | Vote | 94 (5.01%) | 3,897 (94.11%) | 299 / 30 | +6.50 (+2.27 to +11.16) |
| Tamil 5% | Mean | 75 (4.00%) | 3,905 (94.30%) | 290 / 13 | +6.69 (+2.94 to +11.00) |

**The gains varied by generator.** At 5%, averaging caught a net 100 more HeyGen clips in Tamil but ten fewer in Hindi. VITS-MMS accounted for 66 of the 109 additional Hindi detections across its two [source groups](/results/audio_combination_generators.csv). The mix differs by language.

**Both combinations took three detectors.** Summing the additional models’ mean inference times on an A100 gives an estimated 116.70 ms extra per Hindi clip and 131.77 ms per Tamil clip, above 29.27 and 31.94 ms for MMS-300M alone. These estimates use all splits and assume sequential inference. We did not time a combined implementation.

We compared 2,531 genuine and 5,582 fake Hindi clips and 1,876 genuine and 4,141 fake Tamil clips. Four evaluation clips were too short. The [full results](/results/audio_combination_rules.csv) include paired intervals for false-alarm changes. Intervals hold the rules and cutoffs fixed. Missing speaker IDs limit precision and both MMS-300M and DF Arena 1B have possible Common Voice overlap. These exploratory comparisons do not establish that the gains or budgets will hold on another collection.

## Simulated sharing

We tested two detectors on the same clips before and after processing. These are offline simulations of operations used in online sharing. We sent no recordings to messaging services and made no measurements of any app.

| Panel | Genuine clips used to set the cutoff | Held-out recordings |
| --- | --- | --- |
| AASIST on [Urdu CSALT](https://aclanthology.org/2024.findings-acl.861/) | 200 from five speakers | 120 genuine and 120 synthetic from 12 other speakers, equally split between VITS and Tacotron for the fakes |
| Xception on [HiDF](https://doi.org/10.1145/3711896.3737399) | 40 videos from the Indian group | 50 other Indian-labelled base videos and the 50 face swaps made from them |

The Indian label refers to the original face. The swapped-in face can belong to another group. HiDF supplies neither language nor the tool used per swap. Both collections allow non-commercial research under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The originals and edited copies stayed private.

We kept the weights and [shared preprocessing](evaluation.md) fixed throughout, including face detection on each version and mean pooling. A score had to exceed the first genuine calibration score that would take false alarms above 5%, counting down from the highest. Ties at that cutoff stayed unflagged. Evaluation clips played no part in the choice.

### What changed

- **Speech.** We used 16 kHz mono with 20 ms Opus frames in Ogg at a constant 32 kb/s for the control or 12 kb/s for one or two passes. The other tests preceded a single control encode. We resampled to 8 kHz and back with soxr or added Gaussian noise at 20 or 10 dB signal-to-noise ratio, scaling the same seeded noise per recording by full-clip RMS.
- **Video.** We encoded all frames as H.264 with x264, the veryfast preset, YUV 4:2:0 and the source average frame rate. The control used constant rate factor (CRF) 18. Heavier compression used CRF 36 once or twice. The spatial test halved both dimensions with bilinear scaling before the control encode. Xception sees only the picture.
- **Pairing.** The second pass encoded the decoded first pass. Each other condition started with the unchanged recording. We counted a flip only when both versions scored, and counted failures over all attempted clips. The 95% intervals use 2,000 paired bootstrap draws of speakers or source videos with the cutoff held fixed. They describe this small panel and omit uncertainty in calibration.

### Urdu speech

**The aggregate hides opposite changes by generator.** After adding noise at 10 dB and encoding, AASIST caught 43 of 60 VITS clips, up from 24. It caught 20 of 59 Tacotron clips, down from 48. Against the matched 32 kb/s control, detection rose by 30.0 percentage points for VITS (95% interval 5.0 to 55.0) and fell by 52.5 points for Tacotron (41.7 to 63.6). The recordings differ between generators, so this comparison alone cannot explain why.

Each row compares the processed version with the original. A flip in either direction counts once. The last column instead shows the net change in detection, in percentage points.

| Processing | False alarms / 120 | Real flips | Fakes caught / 119 | Fake flips | Detection change (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 13 | | 72 | | |
| Opus 32 kb/s control | 13 | 0 | 76 | 6 | +3.4 (0.0 to 6.9) |
| Opus 12 kb/s | 14 | 1 | 91 | 23 | +16.0 (6.6 to 26.5) |
| Opus 12 kb/s twice | 15 | 2 | 94 | 28 | +18.5 (6.7 to 29.7) |
| 8 kHz round trip + control | 19 | 6 | 95 | 23 | +19.3 (7.6 to 32.5) |
| Noise at 20 dB + control | 6 | 9 | 60 | 30 | −10.1 (−21.8 to 2.5) |
| Noise at 10 dB + control | 7 | 16 | 63 | 61 | −7.6 (−21.0 to 5.1) |

One Tacotron recording failed in every version. All other clips scored throughout. The 10 dB treatment flipped 51.3% of decisions on scored fakes (41.7% to 60.8%). At 12 kb/s the second pass changed 13 decisions compared with the first, with only three more fakes caught overall. The 8 kHz round trip added six false alarms compared with the control, a rise of 5.0 points (0.8 to 10.8).

### Face swaps

**Heavy compression erased the few detections Xception made.** It caught eight of 50 swaps on the original videos and six after the control encode. At CRF 36 it caught none, a drop of 12 points relative to the control (4 to 22). Halving the dimensions instead added seven detections and four false alarms relative to the control. Every video scored in every condition.

| Processing | False alarms / 50 | Real flips | Swaps caught / 50 | Fake flips | Detection change in points vs original (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | | 8 | | |
| H.264 CRF 18 control | 0 | 0 | 6 | 2 | −4 (−10 to 0) |
| H.264 CRF 36 | 0 | 0 | 0 | 8 | −16 (−26 to −6) |
| H.264 CRF 36 twice | 1 | 1 | 0 | 8 | −16 (−26 to −6) |
| Half width and height + control | 4 | 4 | 13 | 5 | +10 (2 to 20) |

The 5% calibration limit gave 13 false alarms in 120 unprocessed genuine speech clips and none in 50 genuine videos. Both runs reproduced the original positive and failure counts from archived scores. Xception’s calibration cutoff differed from the archive by 0.00010. These small panels test sensitivity at one cutoff per detector. A zero count leaves uncertainty about future recordings, even when every bootstrap draw is zero. The panels use different detectors and datasets, so they cannot establish that one medium is more robust.

[All paired counts, changes and intervals](/results/sharing.json) · [Reproduction instructions](/results/README.md#simulated-sharing)

## Audio in the wild on Deepfake-Eval-2024

All eleven frozen audio detectors scored all 1,980 clips (1,167 real and 813 fake). We averaged the scores of each clip’s roughly four-second windows, so each clip counts once. The [original study](https://arxiv.org/abs/2503.02857) reports 1,820 audio files and evaluates short segments. The counts and unit of analysis differ.

**DF Arena 1B ranked first** with AUC 0.822 (95% bootstrap interval 0.803 to 0.840) and a 27.0% equal-error rate. At the best threshold allowing up to 5% false positives, it detected 321 of 813 fakes and flagged 56 of 1,167 real clips. At 1%, it detected 168 fakes and flagged 11 real clips. These thresholds describe performance on this set. They would need separate validation before use elsewhere.

**The gap between two online collections is large.** At the same 5% false-positive limit, DF Arena 1B caught 99.7% of fakes on the earlier English-language In-the-Wild collection. Differences in sources, languages, manipulations and recording conditions make it impossible to attribute the gap to any one factor. Deepfake-Eval-2024 includes material submitted for verification, and the release gives no country or language per clip. We use it as an international reference and exclude it from regional comparisons.

### Can a short fake disappear in the average?

We tested DF Arena 1B with 566 sequences of eight window scores from 41 speakers in In-the-Wild. We drew genuine and fake clips from the same speaker, using only clips with one scored window each. Starting from eight genuine windows, we replaced one, two, four or all eight with fake windows. We combined existing scores, so there are no splice noises or transitions to give away a replacement.

| Fake windows out of eight | Mean | Mean of top two | Maximum |
| --- | ---: | ---: | ---: |
| 1 | 22.3% | 38.3% | 98.8% |
| 2 | 96.1% | 99.1% | 99.3% |
| 4 | 99.5% | 99.5% | 99.5% |
| 8 | 99.5% | 99.5% | 99.5% |

Each column caught the fraction shown while flagging 28 of 566 entirely genuine sequences. Over 100 more random draws with one fake window, the mean caught 14.1% to 24.7% and the maximum caught 98.1% to 99.5%. These ranges describe sensitivity to grouping. The experiment shows how a brief, high-scoring fake can be lost in the mean. It cannot tell us which 2024 recordings contain partial edits.

### What happens on the complete recordings?

We reran DF Arena 1B and retained all 56,441 scores from the 2024 collection and 48,385 from In-the-Wild. All three rules caught 99.7% of the older fakes. On Deepfake-Eval-2024, the highest window score caught 78 more fakes than the mean at the same false-alarm budget. That recovers about one sixth of the 60.2 percentage point gap.

| Rule | Caught out of 813 | Detection | Change from mean (95% interval) |
| --- | ---: | ---: | ---: |
| Mean | 321 | 39.5% | baseline |
| Mean of top two | 388 | 47.7% | +8.2 points (+1.8 to +13.0) |
| Maximum | 399 | 49.1% | +9.6 points (+3.7 to +15.1) |

We set each cutoff from the genuine scores alone, allowing 58 false alarms among 1,167 genuine recordings. With the mean, a slightly stricter cutoff gives the same 321 detections with 56 false alarms, the operating point quoted above. We resampled genuine and fake clips separately 2,000 times, pairing the rules on the same clips and resetting the cutoffs. Shared sources may make these intervals too narrow.

**Longer genuine recordings pay a price.** Among 227 genuine clips with more than 30 windows, false alarms rose from 9 with the mean to 31 with the maximum (4.0% to 13.7%). In an exploratory check, we limited false alarms separately for 1–6, 7–30 and 31 or more windows. The maximum still caught more fakes overall (415 versus 343), but the mean caught more in the longest group (68 versus 58). These are in-sample comparisons. The benchmark keeps its original mean rule.

### Does the maximum help other detectors?

On Deepfake-Eval-2024 the maximum helped five detectors and hurt six. The table counts fakes caught out of 813, each time allowing up to 58 false alarms out of 1,167 genuine clips. All 22 reruns across both collections reproduced their published detection counts with the mean.

| Detector | Mean | Mean of top two | Maximum |
| --- | ---: | ---: | ---: |
| DF Arena 1B | 321 | 388 | 399 |
| DF Arena 500M | 188 | 324 | 361 |
| AntiDeepfake MMS-300M | 261 | 274 | 279 |
| AntiDeepfake w2v2 small | 184 | 209 | 227 |
| Nes2Net-X | 110 | 74 | 78 |
| XLSR-Mamba | 84 | 74 | 73 |
| XLS-R + AASIST | 81 | 50 | 66 |
| AASIST-L | 52 | 60 | 60 |
| AASIST | 60 | 40 | 41 |
| XLS-R + SLS | 133 | 78 | 25 |
| AASIST3 | 55 | 0 | 0 |

DF Arena 500M gained the most (173 extra detections). AASIST3 illustrates the risk of ties. On 478 genuine clips, at least one window scored exactly 1. Any threshold that flags even one fake with the maximum would flag all 478, exceeding the budget.

### Does clip length explain the gap?

DF Arena 1B scored a median of one window per older clip and 13 per newer clip. We restricted both sets to clips with two through six windows and gave each window count equal weight within each class. This retained 12,208 older and 488 newer clips. At a 5% false-positive limit, detection was still 99.8% against 40.4%. Both checks on the older clips use the new window run. Its mean reproduces the published detection rate.

### How does the audio differ?

The older files were all uncompressed 16 kHz PCM. The 2024 fakes were 774 MP3 and 39 AAC recordings. Every detector received mono audio at 16 kHz. Resampling cannot undo earlier recording and compression differences.

| Median per scored clip | Older real | Older fake | 2024 real | 2024 fake |
| --- | ---: | ---: | ---: | ---: |
| Duration (s) | 3.1 | 4.1 | 48.2 | 57.0 |
| Frames with detected speech | 83.9% | 88.0% | 91.0% | 91.0% |
| Quiet frames | 0.0% | 12.5% | 0.8% | 4.0% |
| Non-quiet background level (dBFS) | −53.4 | −55.6 | −47.3 | −49.7 |
| Frequency below which 95% of power falls (Hz) | 1,500 | 1,267 | 2,000 | 1,733 |

The newer fakes contain less quiet time despite being much longer. Speech is an estimate from WebRTC voice activity detection. We measured background level only where the detector found non-speech above −60 dBFS. That can include music or missed speech. The two datasets have different sources, so this comparison cannot isolate the effect of compression.

### Which fakes do the detectors miss together?

All eleven detectors lose AUC on Deepfake-Eval-2024. At a 5% false-positive limit, nine catch fewer fakes. Each of the eight that caught over 80% on In-the-Wild loses at least 60 percentage points. Keeping each detector’s older equal-error threshold fixed reduces detection for all eleven.

**All eleven missed the same 352 of 813 fakes** at their separate 5% limits. Flagging a clip when any detector fires catches 461 fakes (56.7%) but flags 311 genuine clips (26.6%). Requiring at least four votes brings false alarms down to 48 of 1,167 (4.1%) and catches only 190 fakes (23.4%). DF Arena 1B alone caught 321 under the same 5% limit. Switching that detector to the maximum recovered 74 of the shared misses, but it also lost 29 fakes the mean had caught.

The 352 shared misses were longer (median 61.2 versus 47.6 seconds). We matched 268 missed fakes to detected ones of the same codec and window count, minimizing differences in duration. Their durations differed by 0.32 seconds on average. We found no clear difference in speech fraction, quiet time, spectral roll-off or bitrate. For the 234 pairs with measurable background levels, misses averaged 2.0 dB louder, but the interval included zero (−0.02 to +4.03 dB). The intervals account for five comparisons and condition on the matched pairs.

**What the labels tell us.** The authors’ comments mention lip sync for 92 of the 352 shared misses (26.1%) and 122 of the other 461 fakes (26.5%). In a separate review of 50 random notes per group, with detector decisions hidden, only four of the 100 explicitly described altered audio. A missing explanation does not imply a wrong label. We kept the supplied labels. The [audio labelling guide](https://arxiv.org/html/2503.02857v1) describes additional checks, including model-assisted decisions.

[Aggregate tables and reproduction instructions](https://github.com/Colombo-HCI-Lab/deeptrace-bench/blob/main/results/README.md#wild-audio)

## Video: HiDF

**HiDF shares real footage with [FakeAVCeleb](#face-swaps-lip-sync-and-cloned-voices-fakeavceleb).** All 392 HiDF originals with base IDs starting in *f* match original interviews there, one to one, by archive CRC-32, uncompressed size and picture measurements. None of the 3,969 *c* originals match. The two benchmarks cannot serve as independent replications. Of the 85 shared interviews in FakeAVCeleb’s South Asian group, 34 fall in HiDF’s Indian group. The datasets use different categories.

The [training overlap check](evaluation.md#contamination-verdicts) excludes HAVIC and MRDF from both HiDF sets and flags AVH-Align for a shared source. The quick set includes 178 of the shared originals.

By race, for GenD, SBI and Xception: AUC, and the false-positive rate (FPR) on real faces at each model's global threshold.

| Group  | Real / fake | GenD AUC | GenD FPR | SBI AUC | SBI FPR | Xception AUC | Xception FPR |
| ------ | ----------: | -------: | -------: | ------: | ------: | -----------: | -----------: |
| Asian  | 215 / 206   | 0.963    | 13%      | 0.897   | 21%     | 0.844        | 31%          |
| Black  | 456 / 241   | 0.966    | 6%       | 0.891   | 22%     | 0.789        | 20%          |
| Indian | 90 / 65     | 0.940    | **28%** (25/90) | 0.865   | 21%     | 0.782        | 32%          |
| Latino | 194 / 365   | 0.954    | 11%      | 0.879   | 20%     | 0.851        | 21%          |
| White  | 3,406 / 3,484 | 0.951  | 12%      | 0.876   | 20%     | 0.797        | 28%          |

- **Ranking barely moves.** "Indian" has the lowest AUC for all three models, but its intervals are wide (GenD 0.901 to 0.972) and overlap the rest. Across groups GenD spreads 2.6 points and SBI 3.2, so race doesn't meet decision 4's AUC rule.
- **False alarms do.** Across all 24 face detectors, 11 have their highest false-positive rate in the Indian group. For GenD the [gap against the rest](evaluation.md#metrics) is 16.6 percentage points. SBI’s highest rate is in the Black group, 2.7 points above the rest.
- **The generated-video detectors don't help on face swaps.** On all of HiDF DeMamba scores 0.486, at chance, and D3 0.646.
- **The voice gives little help.** HiDF’s fakes retain the original voice. LipFD leads the four eligible audio-visual detectors at 0.685, behind 20 face detectors. AVFF scores 0.562, AVH-Align 0.506 and AVAD 0.465.
- **How much of the Indian group’s gap survives resampling?** Of the 11 face detectors with the highest rate in this group, ten have archived scores for this check. The [joint 95% intervals](evaluation.md#uncertainty-in-false-alarm-gaps) stay above zero for three. They account for looking across all five groups and 25 eligible detectors with archived scores, including four audio-visual models. The Indian group has only 90 real base videos. GenD’s lower limit is close to zero.

**The mix of videos accounts for most of FTCN’s gap.** The first letter of the base video ID separates two sets of files. The 392 videos marked *f* have a median of 141 frames and a median detected face width of 119 pixels. The 3,969 marked *c* have 72 frames and a width of 233 pixels. Source and resolution vary together, so a comparison across these families cannot isolate either effect.

| HiDF base videos | Indian group | Other groups | FTCN false alarms, Indian | FTCN false alarms, others |
| --- | ---: | ---: | ---: | ---: |
| c | 56 | 3,913 | 17.9% | 15.6% |
| f | 34 | 358 | 85.3% | 84.1% |

Videos marked *f* make up 38% of the Indian group against 8% of the rest. Giving the rest the [same mix](evaluation.md#checking-what-drives-a-gap) reduces FTCN’s gap by **20.1 percentage points** (joint 95% interval +13.0 to +27.3). Among the 85 Indian clips with an exact frame-count match, the gap is also 1.9 points.

| Detector | Observed gap (points) | Joint 95% interval | Same mix (points) | Joint 95% interval after adjustment |
| --- | ---: | ---: | ---: | ---: |
| Forensics Adapter | +22.5 | +6.9 to +38.0 | +20.6 | +5.6 to +35.5 |
| FTCN | +22.0 | +6.5 to +37.5 | +1.9 | −13.1 to +16.8 |
| GenD | +16.6 | +1.1 to +32.1 | +16.9 | +1.9 to +31.8 |

- **Forensics Adapter and GenD still flag more Indian clips within both sets of files.** Matching on the letter, face width, detection confidence and padding retry leaves gaps of 20.2 and 16.3 points. Matching on the letter, age and gender gives 19.8 and 15.3 points. All three detectors scored all the real clips. These checks leave the cause open.
- **Changing the threshold has a cost.** At a pooled false-alarm rate of 5%, the gaps after balancing the mix are 19.1 points for Forensics Adapter, 5.2 for FTCN and 10.6 for GenD. FTCN catches only 40% of fakes there, down from 78% at the overall EER threshold.

The table follows the original three findings. In the [wider comparison](/results/gap_drivers.csv), the separate GenD PE-L model also has a positive interval after balancing the mix (+16.9 points, +2.0 to +31.8). Its original interval included zero.

**Can measured recording differences explain the gaps?** Within each family we kept the common resolution and [balanced nine picture and file measurements](evaluation.md#image-quality-and-recording-conditions). In the 512 × 512 clips, the Indian group had brighter pictures on average (78 versus 70 on a 0–255 scale) and higher contrast (50 versus 45). The gaps changed little. All intervals for the change include zero.

| False-alarm gap in percentage points | c, 512 × 512 (56 vs 3,793) | f, 224 × 224 (34 vs 354) |
| --- | ---: | ---: |
| Forensics Adapter, before → balanced | +15.3 → +15.0 | +28.8 → +26.9 |
| GenD, before → balanced | +17.2 → +17.1 | +16.3 → +16.6 |
| FTCN, before → balanced | +2.0 → +2.9 | +0.3 → −3.0 |

**What happens if we change the same footage?** On 64 genuine clips, FTCN gave higher fake scores when we reduced detail or darkened the aligned face. For example, on *c* clips, blur raised the mean score from 0.076 to 0.565. The paired increase was 0.488 (95% interval 0.328 to 0.646). JPEG re-encoding had little effect there.

| Mean change in FTCN score (0–1) | c, 32 windows | f, 32 windows |
| --- | ---: | ---: |
| Halve width and height, then restore | +0.393 | +0.319 |
| Gaussian blur | +0.488 | +0.334 |
| Darken by 25% | +0.163 | +0.169 |
| Brighten by 25% | −0.031 | +0.025 |
| JPEG quality 70 | +0.001 | −0.086 |

This [pilot](/results/ftcn_quality.csv) measures one 32-frame window per clip. It shows sensitivity to the edits. It cannot establish how much they explain the original full-video disparity. Each family has just 16 windows per group and every interval for a difference in response between groups includes zero.

**The remaining gaps survive a closer look at faces.** In the 512 × 512 videos, the Indian group had less eye-line tilt on average (5.8° versus 7.2°), higher face contrast (33.5 versus 30.3) and faster movement of the eye midpoint (0.61 versus 0.53 eye separations per second). These are [summaries of detected landmarks and pixels](/results/face_measures.csv). Both the camera and the person can move.

Balancing [14 face measures](evaluation.md#face-characteristics-and-false-alarms) lowered the comparison group’s false-alarm rate for Forensics Adapter and GenD, widening both gaps. For example, GenD still flagged 16 of the 56 Indian clips. Its rate on the other 3,793 clips dropped from 11.3% to 8.5% after weighting. Balancing movement alone changed the gaps for GenD and Forensics Adapter by less than 0.4 percentage points each.

| Detector, 512 × 512 originals | Observed gap | Balanced for face measures (pointwise 95% interval) | Balanced for face and recording measures |
| --- | ---: | ---: | ---: |
| Forensics Adapter | +15.3 | +18.6 (+7.6 to +30.8) | +17.9 |
| GenD | +17.2 | +20.1 (+9.1 to +31.0) | +19.1 |
| FTCN | +2.0 | +4.3 (−4.4 to +14.5) | +4.5 |

Gaps are in percentage points. For both Forensics Adapter and GenD, the interval for the widening includes zero when we balance the recording measures too. These are exploratory checks on the same clips.

The *f* family is less stable. Only 34 Indian clips share the common resolution. Balancing all face measures reduces the effective comparison sample from 354 to 76. The estimated gaps are +32.6 points for Forensics Adapter, +13.8 for GenD and +3.0 for FTCN. The weights failed to balance in 11 of 1,000 draws, rising to 461 when we included the recording measures. We omit intervals for those adjustments.

**Which changes to a face affect FTCN?** The [same 64 windows](/results/ftcn_face.csv) reproduced all earlier baseline scores. On the *f* interviews, repeating a single frame reduced the mean score from 0.634 to 0.026. Reversing the sequence brought it to 0.592. Freezing removes every change over time, including camera shake and compression fluctuations, so this result cannot single out facial motion.

Covering the eyes or mouth lowered the mean score on both families. The differences from covering an equal area higher in the crop were uncertain. All four paired intervals include zero. No group difference in response survived the joint check. With 16 clips per group in each family, even sizable differences remain possible.

**FTCN reacts strongly to frame timing.** On the same 64 genuine windows, a fixed horizontal shift of one pixel barely changed the mean score. Alternating one pixel left and right pushed the mean close to 1 in both families. Even a single still frame with this alternating shift scored 0.992 on *c* and 0.994 on *f*. Alternating JPEG qualities on a still frame also scored above 0.97 in both families. Those tests isolate sensitivity to an imposed change. They cannot establish how often similar changes arise naturally.

| Mean FTCN score on the [controlled windows](evaluation.md#frame-timing-and-alignment-stability) | c (32) | f (32) |
| --- | ---: | ---: |
| Original | 0.076 | 0.634 |
| Fixed one-pixel shift | 0.074 | 0.641 |
| Alternating one-pixel shift | 0.999 | 0.977 |
| Counteract fast landmark movement | 0.362 | 0.874 |
| Apply the opposite correction | 0.289 | 0.810 |
| Hold every other frame twice | 0.395 | 0.018 |

The correction reduced rapid landmark movement in 63 of 64 windows, yet scores rose by 0.285 on *c* and 0.241 on *f*. Both [joint 95% intervals](/results/ftcn_temporal.csv) exclude zero. Moving the image in the opposite direction had a similar effect, with no clear difference between directions. A correction that jumps between integer offsets can itself change the temporal signal. Holding alternate frames had opposite effects across families. We found no exact grayscale repeats in the sampled adjacent pairs.

**A group difference after shuffling did not replicate clearly.** On *f*, the change in score was 0.550 higher for the Indian group than for the comparison group (joint 95% interval +0.164 to +0.937). The difference remained +0.578 after dropping the window with the largest landmark jump. In a [follow-up on 36 different interviews](/results/ftcn_shuffle.csv), the difference was +0.130 (pointwise 95% interval −0.283 to +0.530).

**Do natural fluctuations explain the false-alarm gaps?** In the [highest fifth of landmark jitter](/results/ftcn_jitter.csv), the two families had similar median displacements, yet FTCN flagged 170 of 698 *c* videos (24%) and 136 of 150 *f* videos (91%). On the 512 × 512 *c* clips, balancing both landmark and pixel changes moved the GenD gap from +17.2 to +17.7 percentage points, Forensics Adapter from +15.3 to +16.3 and FTCN from +2.0 to +3.1. In both families, every pointwise interval for the change in the gap includes zero. Camera movement, tracking errors and compression remain intertwined.

## Face swaps and reenactment: FaceForensics++

FF++ is home ground for 19 of the video detectors here: they trained on its training split and are scored on its test split, which holds other videos. That gives the score each one drops from elsewhere. Five detectors that never trained on it are scored too. The set is the official c23 test split: 140 real videos and 700 fakes, 140 from each of five methods. GenConViT and TALL-Swin are refused, since we can't tell which FF++ videos they saw.

- **At home the 19 score 0.859 to 0.995, with a median of 0.919.** The same 19 have a median of 0.804 on HiDF, 0.716 on INDIFACE and 0.603 on MAVOS-DD Hindi. Leaving home isn't always a drop, though: on InDeepFake their median is 0.979.
- **Even at home, a method missing from training gets through.** At their overall equal-error thresholds the nine DeepfakeBench detectors miss at most 11% of the four methods FF++ began with, but 67 to 79% of FaceShifter, which was added later and which DeepfakeBench doesn't train on. That one method is why most of them stop near 0.92.
- **The models that read motion lead here too.** RealForensics (0.995), FTCN (0.993) and LipForensics (0.988) miss only 6 to 16% of FaceShifter.
- **Reenactment is the blind spot of the detectors that didn't train here.** The DFDC winner scores 0.789 (95% CI 0.749 to 0.824) and UnivFD 0.744 (0.704 to 0.780). They miss 2% and 13% of Deepfakes clips and 6% and 10% of FaceSwap's, but 50% and 46% of Face2Face's and 59% and 66% of NeuralTextures', which change a face's expression rather than its identity.
- **The generated-image and generated-video detectors don't transfer.** DeMamba (0.507) and NPR (0.531) are at chance and D3 is just above it (0.576, 0.522 to 0.632), as on Celeb-DF v2.
- **The sample is small.** With 140 real videos, differences of a few points between methods are noise.

## Faces and talking heads: MAVOS-DD Hindi

All 26 video models were scored on all of HiDF (8,722 clips) and all of MAVOS-DD Hindi video (7,513 clips), and all 43 detectors on MAVOS-DD's audio-visual set. TALL-Swin, AVFF and MRDF trained on MAVOS-DD's other languages, so they know most of these generators; [the next section](#detectors-trained-on-mavos-dds-other-languages) covers them. TPR at 5% FPR is the share of fakes caught when 5% of real clips are flagged.

- **MAVOS-DD Hindi is the hard set.** Of the 24 face detectors, 20 score 0.08 (SPSL) to 0.47 (the DFDC winner) lower than on HiDF and FTCN loses 0.01. UnivFD and NPR gain 0.02 to 0.03, and TALL-Swin, which knows the generators, 0.24. The nine DeepfakeBench detectors other than Effort fall to 0.53 to 0.63, close to chance. Most of its fakes are audio-driven talking heads, which frame-level face-swap detectors weren't trained on, and it has no lip-sync fakes.
- **Motion over time is what holds up.** FTCN, which looks at short clips rather than single frames, leads (0.854) and is the only model that catches more than half the fakes at a 5% false-alarm rate (0.54). RealForensics, also temporal, keeps 0.779; of the frame-level models GenD PE-L (0.798) and SBI (0.777) do best.
- **The DFDC winner is backwards.** It scores 0.859 on HiDF but 0.390 here, flagging 59% of real Hindi videos and missing 98% of EchoMimic's and 94% of Sonic's talking heads, though it matches upstream within 1e-5 per face crop. GenConViT also falls to chance (0.541).
- **Talking heads are the frame models' blind spot, and the temporal and audio-visual models' strength.** GenD PE-L misses 78% of EchoMimic's talking heads at its EER threshold while catching 82 to 95% of face swaps. FTCN catches every EchoMimic clip and 98% of LivePortrait's, though it misses about half of MEMO's and Sonic's. HAVIC, which reads audio and video together, misses only 4 to 6% of the talking heads but about half the swaps, so it sits mid-table (0.692). Per-generator miss rates are in each run's `by_method.csv`.
- **The pattern holds across the face detectors.** Share of each generator's fakes missed at each model's own EER threshold, averaged over all 24:

  | Generator | Type | Mean miss | Worst model |
  | --------- | ---- | --------: | ----------- |
  | EchoMimic | audio-driven talking head | 73% | DFDC winner, 98% |
  | MEMO | audio-driven talking head | 68% | Forensics Adapter, 90% |
  | Sonic | audio-driven talking head | 63% | DFDC winner, 94% |
  | Roop | face swap | 33% | FTCN, 61% |
  | HifiFace | face swap | 27% | DFDC winner, 52% |
  | InSwapper | face swap | 26% | SPSL, 47% |
  | LivePortrait | face reenactment | 24% | TALL-Swin, 80% |

  Every model but TALL-Swin misses more talking heads than face swaps on average, and 21 of the 24 miss each talking-head generator more often than any face swap (not TALL-Swin, FTCN or SBI). This set alone can't separate "Hindi" from "talking head"; the [language control](#the-language-control-mavos-dd-german) does.
- **The audio-visual models that never saw these generators fare no better.** AVH-Align (trained on English AV-Deepfake1M) sits at chance (0.520): it catches 92% of Roop face swaps and 87% of MEMO talking heads but misses 76% of Sonic's and 61% of LivePortrait's. AVAD scores 0.433 (95% CI 0.419 to 0.445), below chance, having learned only from real talking faces. LipFD, the lip-sync specialist, scores 0.544: it flags 82% of LivePortrait and 84% of Roop fakes but only 15% of EchoMimic, 33% of Sonic and 40% of MEMO.
- **DeMamba catches the talking heads the face models miss.** Built for fully generated video, it scores 0.689 on all of MAVOS-DD Hindi video and misses almost none of EchoMimic's, MEMO's or Sonic's talking heads (0 to 1% at its EER threshold), but about 60% of the face swaps (HifiFace 64%, InSwapper 61%, Roop 58%) and 31% of LivePortrait's. That is the mirror image of the frame models above, so the two kinds together cover this set's fakes better than either alone. D3 is below chance (0.473), missing 40 to 78% of every generator. On the audio-visual set they score 0.646 and 0.479.
- **The SBI-style detectors don't carry SBI's lead here.** LAA-Net scores 0.839 on HiDF but 0.633 here, and FakeSTormer 0.772 and 0.577, against SBI's 0.877 and 0.777. UnivFD, the generic AI-image detector, does slightly better here (0.685 to 0.710), perhaps because many fakes are fully generated.
- **Video models treat voice-only fakes as real, as they must.** On the audio-visual set, 24 of the 26 (not the DFDC winner or D3) score below their video-set number (FTCN 0.854 to 0.771, GenD PE-L 0.798 to 0.722, SBI 0.777 to 0.714), flagging 28 to 58% of the kNN-VC clips, whose video is untouched, about their rate on real videos (30 to 56%). kNN-VC is about a fifth of the set's fakes, so the drop is expected, and FTCN still leads.
- **Most audio-visual models don't catch voice-only fakes either.** HAVIC flags 40% of kNN-VC clips against 38% of real videos, AVH-Align 51% against 48%, LipFD 47% and 47%, AVAD 49% against 55%. The two trained on MAVOS-DD's other languages flag more of them, AVFF every one against 22% of real videos and MRDF 55% against 32%. For AVFF that may be the sound's sample rate rather than the voice, since it [reads low-rate sound as fake](#detectors-trained-on-mavos-dds-other-languages); the clips' rates weren't checked. A voice-only fake still needs an audio detector: the post-trained ones separate kNN-VC from real clips almost perfectly.
- **The audio models flag more of the face-only fakes than chance allows.** The four post-trained models (both DF Arena and both AntiDeepfake) score 0.77 to 0.82 on the audio-visual set, against 0.999 or more on MAVOS-DD's audio, and flag every kNN-VC clip. They also flag 61 to 66% of the face-only fakes against 26 to 30% of real videos, though MAVOS-DD doesn't say whether those fakes' audio is real; AASIST and AASIST-L rank the set's fakes below its real clips (0.44 and 0.45). Something in those fakes' audio differs from the real clips', perhaps re-encoding by the generators ([shortcut probe](#the-shortcut-probe)), so an audio model's score on this set may partly measure the set's processing.

## Detectors trained on MAVOS-DD's other languages

MAVOS-DD's authors released three detectors fine-tuned on six of its languages: TALL-Swin (faces only), AVFF and MRDF (faces and voice). Hindi and German were held out, but the generators weren't, so these are not zero-shot scores. They show what training on the same generators in other languages buys.

- **AVFF is the best detector here on MAVOS-DD Hindi's audio-visual set.** It scores 0.860, against 0.824 for the next best, DF Arena 500M. It catches every EchoMimic, MEMO and kNN-VC clip and nearly all of Sonic's, but misses 59% of InSwapper's face swaps and half of Roop's.
- **TALL-Swin gains less.** It scores 0.734 on the Hindi video set and 0.745 on the German one, behind five detectors that never saw the generators. It misses 80% of LivePortrait's clips.
- **MRDF is AVFF's mirror image.** It scores 0.753 on the same set. It misses only 2% of InSwapper's face swaps and 8% of HifiFace's, but 37 to 47% of the audio-driven talking heads, 45% of the cloned voices and 62% of LivePortrait's clips.
- **On German, AVFF leads by more.** On the [German audio-visual share](#the-language-control-mavos-dd-german) it scores 0.901, against 0.742 for the next best, DF Arena 500M, and MRDF scores 0.712.
- **None of it carries over to other datasets.** TALL-Swin scores 0.44 to 0.58 on every other full face-swap set, Celeb-DF v2 included (0.506), and about 0.72 on the two generated-video sets. AVFF scores 0.608 on InDeepFake, 0.562 on HiDF, 0.500 on AV-Deepfake1M and 0.353 on FakeAVCeleb.
- **AVFF mistakes a low sample rate for a fake.** It reads sound at the file's own rate. On these three sets and MAVOS-DD Hindi, clips below 44.1 kHz get a median score of 1.0, real or fake. All of AV-Deepfake1M and nearly all of FakeAVCeleb's real clips are at 16 kHz, so AVFF can't be judged there. Its MAVOS-DD results aren't explained by this: every real clip there is at 44.1 kHz, and on the 44.1 kHz clips alone AVFF still scores 0.846 on Hindi's quick share and 0.875 on German's.

## The language control: MAVOS-DD German

MAVOS-DD's German subset has the same eight generators as its Hindi one, so it tells "Hindi" apart from "a hard set of fakes". All 26 video models were scored on its [quick share](method.md#key-terms) (up to 300 videos per generator, 2,701 scored) and on MAVOS-DD Hindi's quick share with the same cap and seed (2,494). Both are columns of the grid.

- **The drop isn't about Hindi.** 21 of the 26 models score lower on German than on Hindi, 18 of them by 0.05 (GenD PE-L, the DFDC winner) to 0.19 (FFD). DeMamba, Forensics Adapter and D3 drop by 0.02 to 0.04, with overlapping intervals. LAA-Net and TALL-Swin score within 0.01 of their Hindi results, and three score higher on German: FakeSTormer by 0.02, inside the intervals, Effort by 0.05 and NPR by 0.08, from just below chance to just above it. What makes MAVOS-DD hard is its fakes and its real YouTube clips, not South Asian speakers; HiDF stays the only sign of a South Asian effect in video.
- **On German the frame detectors rank fakes below real videos.** The nine DeepfakeBench detectors released with v1.0.1 and GenConViT score 0.35 to 0.44, below chance with intervals clear of 0.5, and each flags 54 to 67% of German real videos at its equal-error threshold, against 43 to 49% of Hindi's. The DFDC winner is below chance in both (0.324 and 0.373). These models score above chance on Celeb-DF v2 (0.75 to 0.98), so this is how they rank MAVOS-DD's clips, not a reversed score.
- **The generator pattern holds in both languages.** The frame detectors miss 72 to 93% of German talking heads (54 to 83% in Hindi) while catching most face swaps; FTCN and RealForensics still catch nearly every LivePortrait reenactment (3 to 4% missed). Forensics Adapter shows it most sharply: on German it misses 4 to 13% of each face-swap method and 74 to 90% of each audio-driven talking head. Among the face detectors that never saw these generators, GenD PE-L, FTCN and SBI lead in both languages.
- **Effort drops from 0.919 on HiDF to 0.54 to 0.59 here,** like the other FF++-trained models; GenD PE-L keeps more of its lead.
- **The generated-video detectors follow the same pattern.** DeMamba scores 0.696 on German against 0.734 on Hindi's quick share; D3 is below chance in both (0.417 and 0.441).
- **Voice-and-face detectors barely change with the language.** On the audio-visual quick shares, where a changed voice also counts as fake, AVFF (0.901 on German, 0.876 on Hindi), MRDF (0.712, 0.720), HAVIC (0.697, 0.711), AVH-Align (0.542, 0.549) and AVAD (0.383, 0.422) stay within 0.04. Only LipFD drops, from 0.552 to 0.423, by missing more of the talking heads. The same generators trip each of them in both languages: HAVIC misses about 6% of the audio-driven talking heads and about half of the face swaps.

## Generator-level contamination check

DF Arena (500M, 1B) and AntiDeepfake (MMS-300M, wav2vec 2.0 small) score 0.978 or more on almost every open South Asian audio set. Is that because they trained on the same generators, which the [contamination guard](evaluation.md#contamination-verdicts) can't see? A desk check compared each evalset's generators, from its paper or card, with those in every corpus the four models list ([Models](models.md#per-model)).

| Evalset | Generators | Seen in training |
| --- | --- | --- |
| IndicSynth (bn, hi, ur) | XTTS-v2 (base, and fine-tuned on IndicSUPERB for bn and ur), Coqui VITS (bn), FreeVC24 | XTTS-v2 exactly (MLAAD, ASVspoof 5 A29); Bengali VITS probably (MLAAD `bn` VITS); FreeVC24 not found |
| BanglaFake | VITS trained on the SUST corpus | family only (VITS in MLAAD, ASVspoof 5, SpoofCeleb) |
| Urdu CSALT | Tacotron and VITS trained on PRUS | family only |
| MAVOS-DD Hindi audio | kNN-VC | not found |
| SpeechFake (5 languages) | Edge-TTS; SeedVC in Hindi | Edge-TTS is in MLAAD, version unknown; SeedVC not found |
| MLAAD (bn, hi, si) | Bark, XTTS-v2, Coqui `bn` VITS, Edge-TTS (si), and in Hindi IndicF5, Veena, Indri, Ringg Squirrel, Voxtral, OmniVoice, VoxCPM2 | the older systems likely; the store holds MLAAD v11 (2026-08), the models saw about v5 to v8, and Voxtral, OmniVoice and VoxCPM2 (March and April 2026) postdate both models |
| Bangla voices, IndicTTS challenge, BD-GRF6 | unstated | can't be judged |

- **Exact matches are few; family matches are everywhere.** XTTS-v2 in IndicSynth is the clear case. Most other sets share only an architecture (VITS, Tacotron) with something in training, on other speakers and languages.
- **Familiarity doesn't explain the ceiling.** Generators found in no training corpus are caught as well as XTTS-v2. At its EER threshold DF Arena 1B misses 0% of IndicSynth Bengali's XTTS-v2 fakes, 0.9% of FreeVC24's and 0.7% of VITS's, and 0.1% of MAVOS-DD's kNN-VC; DF Arena 500M misses 1.6% of SpeechFake Hindi's SeedVC and 13% of its Edge-TTS. Four AntiDeepfake corpora's voice-conversion lists (DSD, CVoiceFake, DECRO, DiffSSD) couldn't be read, so "not found" is provisional there. Every fake still passes through a neural vocoder of a kind these models trained on.
- **The clean test is on disk but behind the guard.** MLAAD Hindi's Voxtral, OmniVoice and VoxCPM2 folders are systems no model here can have seen, scored against the same real speech as the older ones. The guard refuses MLAAD for all four models, rightly at the dataset level, so there are no per-generator numbers on it. [SEA-Spoof](#sea-spoof-commercial-voices-get-past-the-top-detectors) answers the question instead.

## Cross-corpus audio

Scored and recorded, but not results. The guard refuses MLAAD for the five models trained on it. SpeechFake has no real speech in Bengali, Tamil, Marathi or Malayalam, so those fakes run against read speech from IndicSUPERB; its Hindi fakes run against its own Common Voice Hindi.

- **XLS-R + SLS and Nes2Net-X carry over best** on MLAAD: 0.791 and 0.787 on Bengali, 0.875 each on Hindi (XLS-R + AASIST scores 0.877) and over 0.99 on Sinhala. XLS-R + SLS is the only model that catches more than a third of MLAAD Bengali's fakes at a 5% false-alarm rate; Nes2Net-X catches 26%.
- **The ASVspoof-only AASIST pair is backwards on MLAAD Bengali and Hindi** (0.19 to 0.41), as on IndicSynth Bengali, but not on Sinhala. MLAAD Sinhala has 11,550 real clips to 1,000 fakes, and AASIST-L's 0.812 there catches only 3% of fakes at 5% FPR.
- **SpeechFake splits the models, and the split is the warning.** All four post-trained models score 0.978 or more on all five languages, 1.000 on most, while the other seven run from 0.148 to 0.986 on the same clips (Nes2Net-X from 0.764 to 0.981). The real and fake clips come from different corpora, so a score of 1.000 here may be the corpus and not the fake.
- **The same set runs backwards for the classic models.** AASIST, AASIST-L, XLS-R + AASIST and XLSR-Mamba all fall below 0.33 on Hindi and Malayalam, the pattern in [insight 3](#insights). Nes2Net-X and XLS-R + SLS don't (0.76 to 0.91).
- **BD-GRF6 defeats every model but AASIST3**, which scores 0.952 and catches 71% of its fakes at 5% FPR. The next best is AASIST-L at 0.709; the post-trained AntiDeepfake and DF Arena models sit at chance (0.51 to 0.59). AASIST3 may be telling the recordings apart rather than the fakes: BD-GRF6's fakes were recorded at 8 kHz ([the probe](#the-shortcut-probe)).

## The shortcut probe

The [probe](evaluation.md#shortcut-probe) has run on every South Asian audio set. It asks how well six trivial features, such as loudness and clip length, tell an evalset's real clips from its fakes. The last column of each table is the best speech detector's AUC on the same set.

The cross-corpus sets, whose real and fake clips come from different recordings:

| Evalset | Probe AUC | Mean sample rate, fake / real | Strongest other feature | Best detector |
| --- | --: | --- | --- | --: |
| MLAAD Bengali | 1.000 | 22.05 / 44.1 kHz | duration 0.829 | 0.791 |
| MLAAD Sinhala | 1.000 | 22.05 / 16 kHz | bandwidth 0.963 | 0.997 |
| MLAAD Hindi | 1.000 | 22.05 / 44.1 kHz | duration 0.752 | 0.877 |
| BD-GRF6 | 1.000 | 8 / 37.5 kHz | bandwidth 0.770 | 0.952 |
| SpeechFake Bengali | 1.000 | 16 / 44.1 kHz | silence 0.878 | 1.000 |
| SpeechFake Malayalam | 1.000 | 16 / 44.1 kHz | duration 0.988 | 1.000 |
| SpeechFake Marathi | 1.000 | 16 / 44.1 kHz | duration 1.000 | 1.000 |
| SpeechFake Tamil | 1.000 | 16 / 44.1 kHz | silence 0.930 | 1.000 |
| SpeechFake Hindi | 0.875 | 16 / 16 kHz | rolloff 0.814 | 0.999 |

The same-corpus sets, sorted by what's left once the file's sample rate is taken out, which no detector sees. They are the nineteen speech sets plus the sound of FakeAVCeleb, InDeepFake and MAVOS-DD Hindi's audio-visual set:

| Evalset | Without sample rate | Probe AUC | Mean sample rate, fake / real | Strongest audible feature | Best speech detector |
| --- | --: | --: | --- | --- | --: |
| IndicSynth Marathi | 0.974 | 1.000 | 24 / 44.1 kHz | loudness 0.950 | 1.000 |
| Bangla voices | 0.974 | 1.000 | 24 / 16 kHz | bandwidth 0.907 | 1.000 |
| FakeAVCeleb audio (quick share) | 0.951 | 0.953 | 36.4 / 20.1 kHz | silence 0.942 | 1.000 |
| InDeepFake audio | 0.949 | 1.000 | 21.5 / 44.7 kHz | loudness 0.891 | 0.999 |
| Urdu CSALT | 0.932 | 0.945 | 18 / 16.1 kHz | loudness 0.935 | 0.998 |
| IndicSynth Sanskrit | 0.925 | 1.000 | 24 / 44.1 kHz | loudness 0.918 | 1.000 |
| IndicSynth Hindi | 0.909 | 1.000 | 24 / 44.1 kHz | loudness 0.900 | 1.000 |
| BanglaFake | 0.874 | 0.953 | 22.1 / 24.2 kHz | silence 0.855 | 0.999 |
| IndicSynth Kannada | 0.838 | 1.000 | 24 / 44.1 kHz | loudness 0.781 | 1.000 |
| MAVOS-DD Hindi audio | 0.833 | 0.833 | 44.1 / 44.1 kHz | silence 0.841 | 1.000 |
| IndicSynth Telugu | 0.799 | 1.000 | 24 / 44.1 kHz | loudness 0.790 | 1.000 |
| IndicSynth Urdu | 0.795 | 1.000 | 24 / 44.1 kHz | loudness 0.745 | 1.000 |
| IndicSynth Tamil | 0.787 | 1.000 | 24 / 44.1 kHz | rolloff 0.714 | 1.000 |
| IndicSynth Malayalam | 0.766 | 1.000 | 24 / 44.1 kHz | loudness 0.728 | 1.000 |
| IndicSynth Odia | 0.746 | 1.000 | 24 / 44.1 kHz | loudness 0.745 | 1.000 |
| IndicSynth Gujarati | 0.739 | 1.000 | 24 / 44.1 kHz | rolloff 0.681 | 1.000 |
| IndicSynth Punjabi | 0.733 | 1.000 | 24 / 44.1 kHz | loudness 0.701 | 1.000 |
| IndicSynth Bengali | 0.712 | 1.000 | 23.4 / 44.1 kHz | loudness 0.688 | 1.000 |
| SEA-Spoof Tamil | 0.710 | 0.710 | 16 / 16 kHz | duration 0.670 | 0.973 |
| MAVOS-DD Hindi, audio-visual set's audio | 0.707 | 0.745 | 40.7 / 44.1 kHz | silence 0.656 | 0.824 |
| IndicTTS challenge | 0.699 | 0.699 | 44.1 / 44.1 kHz | loudness 0.682 | 0.997 |
| SEA-Spoof Hindi | 0.696 | 0.696 | 16 / 16 kHz | duration 0.592 | 0.972 |

- **Eight of the 22 same-corpus sets have a strong shortcut a detector can hear.** Without the sample rate the probe still scores 0.87 to 0.97 on IndicSynth Marathi, Sanskrit and Hindi, Bangla voices, FakeAVCeleb, InDeepFake, Urdu CSALT and BanglaFake. A detector's near-perfect score there may owe something to loudness or silence. The probe shows the shortcut is there, not that a detector takes it, so these sets stay in the headline with the probe's score beside them, the first row of [the grid](https://colombo-hci-lab.github.io/deeptrace-bench/results/#all-runs)'s speech table.
- **Where the shortcut is weak, the post-trained models still do well.** On the eight IndicSynth languages where the audible probe stays below 0.80 they score 0.990 or more, and on IndicTTS (0.699) 0.895 to 0.997, so they hear more than these five features there.
- **IndicSynth's fakes are louder than its real speech** in all twelve languages, by 3 to 9 dB on average, and its fakes were saved at 24 kHz or less against 44.1 kHz for the real clips. The two share a source corpus but not the same processing.
- **SEA-Spoof and IndicTTS are the cleanest.** Their real and fake files share one sample rate and the probe stays at 0.70 to 0.71. SEA-Spoof is also the set the strongest detectors find [hardest](#sea-spoof-commercial-voices-get-past-the-top-detectors).
- **On every cross-corpus set but SpeechFake Hindi, the file's sample rate alone separates real from fake.** Detectors hear everything resampled to 16 kHz, so a higher rate leaves little direct trace; an 8 kHz original does: BD-GRF6's fakes carry nothing above 4 kHz, which bandwidth partly picks up (0.770).
- **What the detectors can hear separates them almost as well.** Without the sample rate, one feature alone reaches 0.75 to 1.00 on every cross-corpus set: clip length on SpeechFake Marathi and Malayalam, bandwidth on MLAAD Sinhala, silence on SpeechFake Tamil. A near-perfect detector score there may measure the corpora, not the fakes. The probe without the sample rate hasn't been run on these sets; the strongest single feature gives a rough floor for it.
- **No cut-off follows from the probe alone.** Many same-corpus sets score as high as the cross-corpus ones, so a high score calls for a caution beside the number and doesn't by itself make a set unusable. Urdu CSALT's loudness gap fits the classic detectors' outlying 0.86 there ([the audio tiers](#training-data-sorts-the-audio-detectors-into-tiers)).
- **On MAVOS-DD Hindi's audio-visual set, clip length gives the talking heads away and nothing trivial marks the face swaps.** Duration alone separates EchoMimic, MEMO and Sonic from the real clips (0.99), and silence kNN-VC (0.84). InSwapper's 1,051 face swaps, the largest face-only group, sit at chance (0.52), while HifiFace, Roop and LivePortrait are partly separated by their files' original sample rate (0.67 to 0.69), pointing at re-encoded audio.
- **Which E5 numbers count is the team's call** ([Timeline](progress.md#next)): drop sets a trivial feature separates as well as the detectors do, report each detector beside the probe, or match length, loudness and bandwidth before scoring.

**The picture.** On video sets the probe reads the file (frame size, frame rate, length, bits per pixel) and simple picture traits (sharpness, noise, blockiness, brightness, contrast, saturation), and scores the outer eighth of the frame on its own, which a face swap or lip-sync has no reason to touch. It has run on two sets, each fake method against all the real clips:

| Evalset | Method | Fakes | All traits | Frame's edge only | Strongest trait |
| --- | --- | --: | --: | --: | --- |
| InDeepFake | all six | 4,680 | 0.733 | 0.683 | frame height 0.64 |
| InDeepFake | DeepFaceLab | 820 | 0.983 | 0.586 | bits per pixel 0.98 |
| InDeepFake | FaceSwap | 772 | 0.989 | 0.802 | bits per pixel 0.93 |
| InDeepFake | FSGAN | 772 | 0.989 | 0.960 | blockiness 0.94 |
| InDeepFake | Wav2Lip with E2 TTS or F5-TTS | 772 each | 0.980 | 0.754 | frame height 0.90 |
| InDeepFake | Wav2Lip with SV2TTS | 772 | 0.980 | 0.751 | frame height 0.90 |
| FakeAVCeleb (quick share) | all five | 1,000 | 0.980 | 0.967 | blockiness 0.98 |
| FakeAVCeleb (quick share) | Wav2Lip | 495 | 1.000 | 0.980 | blockiness 1.00 |
| FakeAVCeleb (quick share) | FSGAN | 196 | 0.998 | 0.978 | blockiness 1.00 |
| FakeAVCeleb (quick share) | FaceSwap | 27 | 0.887 | 0.481 | bits per pixel 0.82 |

- **Each InDeepFake method leaves its own processing trace.** One probe over all six scores only 0.733 because the traces differ; one method at a time, it scores 0.980 or more.
- **FakeAVCeleb's files give nearly all its fakes away.** All 1,000 real videos of the quick share are H.264, while 973 of the 1,000 fakes are MPEG-4 and blockier.
- **The detectors don't seem to lean on these traces.** The clips easiest to spot by processing, Wav2Lip's on FakeAVCeleb and FSGAN's on InDeepFake, are the ones face detectors miss most. That argues against a shortcut behind their high scores, but doesn't rule one out for any single detector.

INDIFACE got a [separate check of its picture and file traits](#indian-faces-swapped-onto-indian-video-indiface) before this probe existed.

## Fully generated video: Counterfactual-Deepfake-Bench

Counterfactual-Deepfake-Bench (WVU) has text-to-video talking heads from LTX 2.3, LTX 2.5, Wan 2.2 and HunyuanVideo 1.5, made from one set of prompts that change only the requested race (Indian among seven), gender, age band and lighting. The quick share takes 350 QC-passed clips per generator (1,400, about 200 per race) against 350 MAVOS-DD Hindi real videos, since the set ships no reals. All 26 video models are scored. Two of them, DeMamba (the GenVideo-100K checkpoint) and D3 (training-free), are built for generated video and read whole frames; the other 24 read face crops.

- **DeMamba leads at 0.950** (AP 0.985), though none of these generators is in its training data. D3 scores 0.444, below chance, although it reaches 0.937 on GenVideo-Val ([Reproductions](#reproductions)), so this set defeats it rather than the adapter.
- **The overall AUC is not the finding.** The pairing is cross-corpus: 1280x704 synthetic portraits against YouTube footage, and whole frames carry even more of that format than face crops. Among face-crop models SBI leads at 0.881, then LAA-Net 0.771, TALL-Swin 0.724 (it trained on MAVOS-DD's other languages, and the reals here are MAVOS-DD's) and Xception 0.717; most are 0.50 to 0.70 (RealForensics 0.609, FTCN 0.572), and Forensics Adapter (0.286), UnivFD (0.286), NPR (0.270), Effort (0.270) and the DFDC winner (0.208) rank the YouTube reals as faker than the generated clips.
- **No sign the detectors miss Indian-cell fakes more.** At each model's equal-error threshold, the Indian cell's detection rate is above the mean of the other six for 20 of 26 models (median +0.05); only the DFDC winner ranks it last. DeMamba catches it at 0.89 against 0.88, but does miss the East Asian (0.73) and Southeast Asian (0.78) cells more than the other five (0.89 to 0.96), past noise. With about 200 clips per cell, a gap under about 0.07 is noise. The generators drew the requested race only 28 to 48% of the time (the dataset card's FairFace check), so any race gap is blurred.
- **Age matters far more than race.** Fakes asked for as 18 to 29 are caught more than those asked for as 60 or over by a median 0.26 across the 24 face detectors (20 of 24, not the DFDC winner, Effort, LAA-Net or NPR; RealForensics +0.42, LipForensics +0.44). The whole-frame detectors go the other way: DeMamba catches 60 and over at 0.94 and 18 to 29 at 0.82, D3 0.62 against 0.36. Gender barely matters (female minus male, median -0.01).
- **The generator matters most.** Median detection rate across those 24 models: LTX 2.3 0.81, LTX 2.5 0.57, Wan 2.2 0.39, HunyuanVideo 1.5 0.37. DeMamba reverses it: HunyuanVideo 0.94, Wan 2.2 0.94, LTX 2.5 0.84, LTX 2.3 0.80. So does TALL-Swin (0.85, 0.98, 0.45, 0.36), and NPR catches 0.92 of Wan 2.2 but under 0.10 of either LTX.
- **Rates share one threshold per model, set on these reals,** so they compare across races, ages and generators, but absolute rates move with the real half: the false alarm rate on the Hindi reals runs from 0.12 (DeMamba) and 0.19 (SBI) to 0.71 (the DFDC winner).

## Face swaps, lip-sync and cloned voices: FakeAVCeleb

FakeAVCeleb v1.2 has English VoxCeleb2 interviews, 100 real videos per ethnic group (African, East Asian, South Asian, American and European Caucasian), each faked by face swap (FaceSwap, FSGAN), lip-sync (Wav2Lip), a cloned voice (RTVC) or a mix. Fakes swap within one ethnicity and gender. The quick shares take 100 videos per track combination and ethnicity (1,000 real and 1,000 fake per track, the same for every model), scored on all eleven audio models, all 26 video models, and AVH-Align, LipFD, AVAD and AVFF. HAVIC and MRDF are [refused](evaluation.md#contamination-verdicts).

- **The fakes are easy for most models.** Of the 24 face detectors, 21 score AUC 0.80 (FTCN) to 0.995 (SBI), among them RealForensics 0.82, Forensics Adapter 0.92, GenD 0.96 and LAA-Net 0.97. UnivFD (0.72), TALL-Swin (0.55) and NPR (0.42) do much worse, as do the generated-video detectors DeMamba (0.65) and D3 (0.53). All five score within 0.02 of that on all of FakeAVCeleb's 21,544 videos, where DeMamba misses 64% of FaceSwap clips and 41% of Wav2Lip's. AVH-Align scores 0.95, but it trained on AV-Deepfake1M, which shares FakeAVCeleb's VoxCeleb2 sources. Nine audio models score 0.96 to 1.00; AASIST (0.39) and AASIST-L (0.43) rank the VoxCeleb2 speech as faker than the cloned voices, as on crowd-sourced South Asian speech ([insight 3](#insights)).
- **Lip-sync is what the video models miss.** At each model's equal-error threshold, the median video model catches every FaceSwap clip, 92% of FSGAN's and 69% of Wav2Lip's (41% for NPR to 95% for SBI), which changes only the mouth. LipForensics, which reads only the mouth, catches 87% of Wav2Lip's but 73% of FaceSwap's; RealForensics catches every face swap but only 49% of Wav2Lip's.
- **South Asian faces get scored faker, real and fake alike.** South Asian AUC is the lowest of the five groups only for Effort (0.903 against 0.912 to 0.942), DFDC-B7 (0.849 against 0.889 and up) and UnivFD (0.683 against 0.687 and up). At each model's overall threshold, though, 23 of the 26 flag more real South Asian videos as fake than the other groups' average (median +5 points; Effort 33% against 12%, Forensics Adapter 26% against 14%, Core 22% against 11%, GenD 17% against 10%; not LAA-Net, DFDC-B7 or LipForensics) and 23 also catch more South Asian fakes (median +4 points; not DFDC-B7, UnivFD or RealForensics). That is the HiDF pattern ([insight 1](#insights)): ranking is even, the scores are shifted. The audio models show no such gap (median 0), except the AASIST pair (12 and 20 points), which is below chance here.
- **The sample is small.** The 200 real South Asian videos are 100 source clips, each once with its real voice and once with a cloned one, so a gap under about 8 points is noise; NPR's (21 points), Effort's (20), Forensics Adapter's (12), Core's and Xception's (10) and GenD PE-L's and EfficientNet-B4's (9) are past it, GenD's (7) is borderline. NPR's says little, since it is below chance here. Gender barely matters (female minus male AUC, median 0.00 for video and audio), except for RealForensics (+0.12).
- **The audio-visual models catch lip-sync, not cloned voices.** On the audio-visual share (fake if either track is), LipFD scores 0.76 and AVAD, which never saw a deepfake in training, 0.81. Both catch nearly every Wav2Lip clip (97% and 96%) but few cloned voices over real video (RTVC: 30% and 52%) and fewer face swaps without lip-sync (FSGAN: 60% and 28%). AVAD's South Asian AUC is the lowest of the five groups (0.74 against 0.80 to 0.86) and it flags 35% of real South Asian videos against 26%; LipFD flags fewer (21% against 33%). With only 100 real videos per group neither gap is past noise. AVFF (0.353) can't be judged here: it [reads the set's 16 kHz sound as fake](#detectors-trained-on-mavos-dds-other-languages) and flags 97% of the real videos.
- **On the audio-visual subset, a third of the fakes have genuine video.** These clips pair cloned voices with unchanged faces. At their respective equal-error thresholds, the 24 detectors that use face crops miss 52% to 75% of these clips, apart from NPR (38%), which is at chance. The median miss rate is 65%, compared with 3% for FSGAN alone and 16% for Wav2Lip alone. Effort flags 49 of the 100 genuine South Asian clips as fake, compared with an average false-positive rate of 24% across the other four groups. Each group has only 100 genuine clips before preprocessing failures.
- **On the full video set, lip-sync is harder to detect than face swaps.** Here a clip counts as fake only if the video track was manipulated. Across the 24 detectors that use face crops on 21,544 clips, the median miss rate at each detector’s equal-error threshold is 31% for Wav2Lip alone, 7% for FSGAN alone and 3% for FaceSwap alone. LipForensics, which reads only the mouth, reverses this: it misses 12% of Wav2Lip's clips and 28% of FaceSwap's. RealForensics misses 49% of Wav2Lip's. Each detector failed to score three to six clips.
- **The files give most of the fakes away, but detectors don't seem to use it.** In the quick video share every real clip is H.264 and 973 of the 1,000 fakes are MPEG-4 and blockier, so simple traits separate them at 0.980, and Wav2Lip's at 1.000 ([the picture probe](#the-shortcut-probe)). Wav2Lip's are still the clips the detectors miss most.
- **The false-alarm gap persists on the full set.** At each detector’s overall equal-error threshold, the median difference between the South Asian false-positive rate and the mean for the other four groups is 4.2 percentage points. It is above zero for 21 of the 24; LAA-Net, the DFDC winner and LipForensics go the other way. Effort flags 31.5% of genuine South Asian clips as fake, compared with 11.8% on average for the other groups; Forensics Adapter flags 26.0% against 13.7%. The full set includes the quick subset, so these comparisons share source clips.
- **Which group has the highest rate?** On the full set the South Asian group ranks highest for 13 face detectors and ties for highest on FTCN. Exceeding the average of the other groups is more common than exceeding every other group. Effort flags 63 of 200 real South Asian video tracks against 94 of 798 in the other groups combined, a [gap](evaluation.md#metrics) of 19.7 percentage points.
- **Two of those 14 gaps have [joint 95% intervals](evaluation.md#uncertainty-in-false-alarm-gaps) above zero.** Across the five ethnic groups and 24 face detectors, Effort’s interval runs from +3.6 to +35.9 percentage points and NPR’s from +6.1 to +38.4. NPR’s [score direction is unsettled](#npr-compression-removes-the-trace-it-reads). Forensics Adapter’s gap of +12.3 points has an interval from −3.8 to +28.5, so the direction here is uncertain despite its positive result on HiDF.
- **Counting cloned-audio copies does little to explain the gaps.** Keeping only [original interviews](evaluation.md#checking-what-drives-a-gap) leaves Effort at 30 false alarms in 100 South Asian videos against 42 in 399 others, a gap of 19.5 points (joint 95% interval +2.8 to +36.2). NPR’s gap is 21.9 points (+5.2 to +38.6). Each detector missed two real tracks during preprocessing, both outside the South Asian group. Balancing gender changes each full gap by less than 0.1 point.
- **The score difference extends beyond one threshold.** On original interviews, a random South Asian clip scores higher than a random other clip 64% of the time for Effort and 67% for NPR, counting ties as half. At a pooled false-alarm rate just under 5%, Effort’s gap on originals drops to 6.0 points while detection of fakes drops from 84% to 74%. The recordings vary across people.
- **Picture measurements explain little of Effort’s gap.** Among 494 original H.264 interviews at 224 × 224 and 25 fps, the 100 South Asian clips were brighter on average (99 versus 94) with higher contrast (57 versus 52). [Balancing recording measures](evaluation.md#image-quality-and-recording-conditions) changes Effort’s gap from +19.6 to +19.2 points and NPR’s from +21.3 to +18.1. Both intervals for the change include zero.
- **The face itself was brighter and higher in contrast** in the South Asian group on average (126 versus 117 grayscale levels, contrast 38 versus 34). [Balancing all 14 face measures](evaluation.md#face-characteristics-and-false-alarms) changes Effort’s gap from +19.6 to +17.0 points. The estimated reduction is 2.6 points (pointwise 95% interval −1.5 to +7.5). Adding the recording measures leaves +17.6 points.
- **NPR is particularly sensitive to which measures we balance.** Balancing face appearance alone reduces the gap by 6.0 points (+2.0 to +11.5). With all face measures, it falls by 3.3 points (−3.8 to +11.0), leaving +18.0. These exploratory comparisons share data and NPR’s score direction remains unsettled.
- **Temporal changes leave sizable gaps on the shared interviews.** Among 388 originals at 224 × 224 with matching HiDF measurements, 85 are in the South Asian group. [Balancing consecutive-frame changes](evaluation.md#frame-timing-and-alignment-stability) reduces Effort’s gap from +18.0 to +15.1 points and NPR’s from +19.0 to +15.3. Both intervals for the reduction include zero. These estimates apply only to the shared subset.
- **Most interviews also appear in [HiDF](#video-hidf).** Among the 108 originals without a matching HiDF file, Effort flagged 6 of 15 South Asian clips and 10 of 92 scored others. NPR flagged 9 and 30 respectively. Each missed one other clip in preprocessing. The small remaining group limits what this check can tell us.

## Indian face swaps and cloned voices: InDeepFake

InDeepFake (Das et al., Pattern Recognition Letters 2025, on request) has 10 to 12 s excerpts of Indian YouTube videos, 407 real and 4,680 fake, faked by face swap (FaceSwap, FSGAN, DeepFaceLab) or by a cloned voice from E2 TTS, F5-TTS or SV2TTS with Wav2Lip lip-sync. Its files record gender and, for part of it, an age band (20 to 40, 40 to 60), but not the language. The video quick share takes 300 clips per method and 300 real (2,100, half each gender); the audio set is all 407 real clips against the 2,316 cloned-voice ones. The audio-visual quick share takes the same 300 real clips against 300 per method. All 43 detectors are scored: 11 audio, 26 video and 6 audio-visual.

- **Full-set results closely match the quick subset.** Across all 5,087 clips, 20 of the 24 detectors that use face crops score within 0.003 AUC of their quick-subset results. TALL-Swin shows the largest change, a rise of 0.011, and UnivFD drops by 0.007. At their full-set equal-error thresholds, 17 of 24 miss more FSGAN swaps than any other method. The median miss rate is 20% for FSGAN and at most 3% for each other method. The three temporal models differ: FTCN, LipForensics and RealForensics miss 20 to 28% of DeepFaceLab's clips, more than of FSGAN's (9 to 13%). LAA-Net, SBI, UnivFD and TALL-Swin miss lip-sync clips most. The temporal three couldn't score 11 clips. The quick subset is part of the full set, so this comparison measures sensitivity to sampling.
- **Most face detectors score near the ceiling on the quick subset.** 22 of the 24 score 0.957 (UnivFD) to 0.999 (GenD); NPR (0.627) and TALL-Swin (0.426) don't. At each model's equal-error threshold, the median one of all 24 misses none of FaceSwap's clips and 2 to 3% of DeepFaceLab's and of each lip-sync method's. FSGAN is the one they miss: median 19%, and among the 22 from 6% for GenD to 34% for EfficientNet-B4.
- **Three groups of face detectors break that pattern.** SBI, UnivFD and LAA-Net catch nearly every FaceSwap and DeepFaceLab clip but miss 10 to 19% of the lip-sync ones. The temporal models miss DeepFaceLab most: LipForensics 29%, FTCN 28% and RealForensics 21%, against 8 to 12% of FSGAN's; LipForensics, which reads only the mouth, misses at most 0.3% of the lip-sync clips. The two weak ones fail differently: NPR catches 86 to 89% of the lip-sync clips but misses 51 to 86% of the face swaps, and TALL-Swin misses 42 to 64% of every method.
- **The generated-video detectors struggle on both samples.** DeMamba stays below chance and D3 stays close to chance. D3 could not score 14 clips on the full set. On the quick subset, DeMamba misses about 73% of each lip-sync method's clips and 41 to 50% of the face swaps at its equal-error threshold, much as on Celeb-DF v2, where both are at chance, and HiDF, where DeMamba is.
- **The better audio-visual models catch the lip-sync, not the face swaps.** On the audio-visual share HAVIC scores 0.958 and misses almost none of the lip-sync or FaceSwap clips, but 48% of DeepFaceLab's and 16% of FSGAN's, flagging 11% of the real clips. AVH-Align is below chance (0.325, 95% CI 0.289 to 0.358) and misses 53 to 72% of every method at its equal-error threshold, as it sat at chance on MAVOS-DD Hindi: its English AV-Deepfake1M training doesn't carry over. LipFD (0.873, 95% CI 0.857 to 0.890) misses at most 1.3% of the lip-sync clips and 1% of FaceSwap's but 62% of DeepFaceLab's and 56% of FSGAN's, flagging 20% of the real clips. AVAD (0.640, 0.605 to 0.675), which learned only from real talking faces, misses 58 to 64% of each face swap, 23 to 25% of the E2 TTS and F5-TTS lip-sync and 6% of SV2TTS's, flagging 40% of the real clips. AVFF (0.608, 0.579 to 0.640) misses 57 to 80% of each face swap, 15 to 16% of the E2 TTS and F5-TTS lip-sync and 1% of SV2TTS's, flagging 41% of the real clips, but it [reads low-rate sound as fake](#detectors-trained-on-mavos-dds-other-languages), so its misses may follow the files' sound rather than the lips. MRDF is near chance (0.552, 0.517 to 0.588) and misses about half of every method but SV2TTS (12%). Catching lip-sync but not face swaps is also [FakeAVCeleb's pattern](#face-swaps-lip-sync-and-cloned-voices-fakeavceleb).
- **Lip-sync is easy here, unlike on FakeAVCeleb,** where the median video model misses 31% of [Wav2Lip's clips](#face-swaps-lip-sync-and-cloned-voices-fakeavceleb). Processing doesn't look like the reason. Simple traits of the file and picture do give each method's clips away (0.980 for each lip-sync method), but on FakeAVCeleb they give Wav2Lip's away completely (1.000) and the detectors still miss many. One possible reason, not tested: these videos are about 900 pixels tall against FakeAVCeleb's 227, so Wav2Lip's low-resolution mouth may stand out more.
- **DeepFaceLab's clips are the cleanest test, FSGAN's the least.** Away from the face, simple picture traits barely tell DeepFaceLab's clips from the real ones (0.586) but do so for FSGAN's (0.960), the method detectors miss most ([the picture probe](#the-shortcut-probe)). The soundtracks differ too: 21.5 kHz on average for the cloned voices against 44.7 kHz for the real clips.
- **The audio splits the models the way the South Asian speech sets do.** Both DF Arena models and both AntiDeepfake models score 0.989 to 0.999, XLS-R + SLS 0.869 and Nes2Net-X 0.770; AASIST3, AASIST-L, AASIST, XLS-R + AASIST and XLSR-Mamba sit at 0.52 to 0.70, flagging 36 to 50% of the real clips. SV2TTS is the voice the AASIST pair misses most (60 and 67%), while XLS-R + AASIST, XLSR-Mamba and Nes2Net-X miss E2 TTS and F5-TTS more (36 to 52%) than SV2TTS (11 to 24%).
- **Gender barely moves most video models' ranking.** For 23 of the 24 face detectors, female minus male AUC on the quick subset runs from -0.03 (UnivFD, 0.940 for women against 0.973 for men) to +0.03 (RealForensics); NPR, a weak detector here, is at +0.10. False alarms don't lean clearly either way: at each model's overall threshold 14 of the 24 flag more real women's videos as fake (median 7% against 5%), and with 150 real videos a gender that is near noise. AASIST is the audio model gender moves most (0.750 for women against 0.608 for men).

## Indian faces swapped onto Indian video: INDIFACE

INDIFACE (Kuckreja et al., FG 2024) swaps the faces of 19 consenting Indian participants onto ten-second YouTube clips of Indian people, with SimSwap (1,008 fakes) and Ghost (828). The 24 face detectors and both generated-video detectors are scored on all 1,836 fakes against the 116 unaltered real clips. Every clip was scored. The altered copies of the real clips that ship with the set are left out ([why](catalog.md#dataset-indiface)).

- **It is the hardest face-swap set here for most detectors.** The median face detector scores 0.705, against 0.780 on HiDF and 0.979 on InDeepFake. All 24 but TALL-Swin score lower than on InDeepFake, and 16 lower than on HiDF. GenD (0.950), its PE-L version (0.947), RealForensics (0.910) and SBI (0.909) hold up best, and Forensics Adapter follows (0.891). The nine DeepfakeBench detectors other than Effort score 0.53 to 0.69, TALL-Swin scores 0.584, and NPR, DeMamba and D3 are at chance.
- **The better detectors react to the swap, but one threshold doesn't fit every video.** Compared only with the real clip it was made from, a fake scores higher 98% of the time for GenD and at least 94% for nine of the 24 face detectors, among them the DFDC winner (94%, though its AUC is 0.786). Scores also vary from one video to the next, enough that a single threshold misses many fakes or flags real clips.
- **Compression doesn't explain the scores.** Every fake was saved once more than its real clip: its background, which the swap leaves alone, is slightly darker and nearly always blockier, as it is when a real clip is re-saved with nothing swapped. So the 116 real clips were re-saved the same way (MPEG-4, OpenCV's default quality) and scored again with seven detectors. AUC against the same fakes moves by 0.001 to 0.016 for GenD, GenD PE-L, Effort, EfficientNet-B4 and RealForensics. SBI, the one detector that rates re-saved clips as more fake, drops from 0.909 to 0.891, and Xception rises from 0.655 to 0.694. Against the re-saved clip, GenD still rates the fake higher 98% of the time.
- **Simple traits don't give the fakes away overall, but Ghost's are easier.** A logistic regression on whole-picture sharpness, noise, blockiness, brightness, contrast and saturation reaches AUC 0.53, with the folds split by target video. File traits alone (size, length, frame rate, bits per pixel) reach 0.63. Those two sets plus the same picture traits measured on the face and on the background reach 0.64 together, 0.66 on SimSwap and 0.82 on Ghost. Real and fake files share one codec and have no sound.
- **SimSwap and Ghost split the detectors.** At their equal-error thresholds FTCN, RealForensics and Effort miss 2 to 3% of Ghost's clips but 27 to 46% of SimSwap's. The DeepfakeBench detectors lean the other way (Xception misses 53% of Ghost's and 22% of SimSwap's). The two methods share no target video, so part of this gap is the videos.
- **The set is small.** The real clips come from 39 videos. Resampling whole videos instead of clips widens GenD's 95% interval to 0.920 to 0.978 and Xception's to 0.599 to 0.722 (from 0.932 to 0.965 and 0.604 to 0.708). The gap between the best four and the DeepfakeBench group survives that; the order within each group doesn't. The set has no gender, age or skin tone labels.

## Newer fakes on familiar videos: Celeb-DF++

Celeb-DF++ (Li et al., 2025) keeps Celeb-DF v2's 178 real test videos and adds fakes from 21 newer methods: face swaps, reenactment and talking faces. All 5,418 videos on its test list are scored. The paper's figures are per video, for detectors trained on FF++ (its Table V). The second column scores only the 340 fakes that come from Celeb-DF v2.

| Model | All fakes | Celeb-DF v2's own fakes | Newer face swaps | Reenactment | Talking faces | Paper, all fakes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RealForensics | 0.975 | 0.809 | 0.982 | 0.992 | 0.985 |  |
| FTCN | 0.947 | 0.828 | 0.930 | 0.937 | 0.983 |  |
| LipForensics | 0.918 | 0.720 | 0.899 | 0.943 | 0.946 |  |
| GenD (PE L/14) | 0.900 | 0.958 | 0.935 | 0.907 | 0.861 |  |
| GenD (CLIP L/14) | 0.852 | 0.955 | 0.877 | 0.826 | 0.837 |  |
| RECCE | 0.801 | 0.814 | 0.754 | 0.864 | 0.788 |  |
| SRM | 0.797 | 0.837 | 0.773 | 0.836 | 0.780 |  |
| Xception | 0.794 | 0.822 | 0.769 | 0.820 | 0.788 | 0.791 |
| Effort | 0.786 | 0.920 | 0.859 | 0.699 | 0.774 | 0.851 |
| UCF | 0.758 | 0.832 | 0.741 | 0.787 | 0.738 | 0.761 |
| CORE | 0.756 | 0.818 | 0.758 | 0.770 | 0.735 |  |
| Forensics Adapter | 0.754 | 0.953 | 0.872 | 0.688 | 0.686 | 0.751 |
| F3Net | 0.748 | 0.806 | 0.725 | 0.783 | 0.732 |  |
| SPSL | 0.733 | 0.801 | 0.714 | 0.715 | 0.747 |  |
| EfficientNet-B4 | 0.732 | 0.818 | 0.701 | 0.725 | 0.743 |  |
| DFDC winner | 0.715 | 0.977 | 0.680 | 0.733 | 0.683 |  |
| FFD | 0.704 | 0.750 | 0.658 | 0.723 | 0.716 |  |
| FakeSTormer | 0.684 | 0.923 | 0.770 | 0.629 | 0.625 |  |
| LAA-Net | 0.648 | 0.943 | 0.857 | 0.507 | 0.555 |  |
| UnivFD | 0.615 | 0.683 | 0.661 | 0.559 | 0.610 |  |
| DeMamba | 0.594 | 0.510 | 0.483 | 0.631 | 0.658 |  |
| SBI | 0.521 | 0.930 | 0.834 | 0.248 | 0.428 | 0.734 |
| D3 | 0.512 | 0.524 | 0.592 | 0.499 | 0.465 |  |
| NPR | 0.481 | 0.501 | 0.528 | 0.579 | 0.381 |  |

- **File format gives most of the fakes away, so read the high scores with care.** Every real video is MPEG-4, while 4,500 of the 5,240 fakes are H.264. No real video is square, while 1,200 of the 1,400 reenactment fakes and 2,071 of the 2,100 talking faces are, most of them 256 or 512 pixels wide. No detector reads the file format, but a face cropped from a small or re-encoded video looks different. How much that moves each score isn't tested.
- **The models that read motion come out on top, but not on the older fakes.** RealForensics (0.975), FTCN (0.947) and LipForensics (0.918) lead, yet on Celeb-DF v2's own fakes they score 0.72 to 0.83, as they do on [Celeb-DF v2](#reproductions). A real gain on newer generators and the format difference would both look like this.
- **Detectors that look for a pasted face lose most on fakes without one.** Forensics Adapter, LAA-Net and SBI score 0.83 to 0.87 on the newer face swaps, but 0.69, 0.51 and 0.25 on reenactment. SBI mostly rates reenacted faces as more real than the real videos.
- **Three of the paper's five figures reproduce.** Xception, UCF and Forensics Adapter land within 0.003, and within 0.02 of the paper's averages for each type of fake. Effort is 0.065 lower; why isn't checked. SBI is 0.213 lower because the paper seems to have run a weaker SBI: its version scores 0.794 on Celeb-DF v2, where SBI's authors report 0.932 and we get 0.930.

## Edits of a fraction of a second: AV-Deepfake1M

AV-Deepfake1M (Cai et al., ACM MM 2024) changes a word or two in a real English clip and regenerates only that moment, in the voice, the lips or both. A typical fake differs from its original for about 0.35 seconds out of 7.5. The quick shares take 2,000 validation clips, 500 for each combination of real and edited tracks.

- **Face detectors are close to chance.** The 26 video models score 0.46 (FTCN, NPR) to 0.59 (GenD PE-L). Three audio-visual models do no better (HAVIC 0.549, AVAD 0.534, LipFD 0.533).
- **AVH-Align does better, on its home dataset.** It trained on 45,000 real clips from here, plus 5,000 to decide when to stop, and its authors publish which. 382 of our 1,500 fakes were edited from those same clips, so they are left out, and it scores 0.764 on the other 1,618 (95% CI 0.738 to 0.787). It finds edited voices (0.85) more easily than edited lips (0.68). It does no better on source videos it trained on (0.759) than on ones it never saw (0.782), so familiarity doesn't explain the score. The file format, below, might explain part of it; we haven't tested that.
- **Audio detectors do a little better.** DF Arena 500M leads at 0.740, then AntiDeepfake MMS-300M at 0.698; the AASIST pair is at chance. The leaders improve as more of the clip is edited: DF Arena 500M goes from 0.69 on the third of fakes with the smallest edited share to 0.80 on the third with the largest.
- **The authors find the same.** Their zero-shot detectors score 0.50 to 0.62 on the test split (SBI 0.551, against 0.552 here, though the splits and labels differ).
- **This is about the scoring, not only the detectors.** Everything here averages one score over the whole clip, which buries a short edit. Finding such edits needs a detector that scores each moment, and none here does.
- **Any edit at all is easier to spot, because of how the files were saved.** Every fake was saved with a newer version of ffmpeg than the real clips, and the sound's bitrate alone tells them apart (AUC 0.94). On the audio-visual labels, where a clip is fake if either track was edited, DF Arena 500M rises to 0.867, and it separates clips whose voice was never touched from real ones at 0.835.
- **So MRDF's 0.988 is probably a file-format score.** Nothing else here comes close. It rates clips with only the lips changed (0.993), only the voice (0.983) or both (0.988) about equally, though it hears just the first 1.2 seconds. We haven't tested this by re-saving the real clips.

## Forensics Adapter beside the other face detectors

Forensics Adapter reproduces on Celeb-DF v2 (0.953) and does well on face swaps: 0.993 on the full InDeepFake set, 0.919 on HiDF and 0.891 on INDIFACE, fifth of the video models on each.

- **It misses what isn't a swap.** On MAVOS-DD Hindi (0.642) it misses 6 to 22% of the face swaps but 77 to 91% of the EchoMimic, MEMO and Sonic talking heads. On Counterfactual-Deepfake-Bench it is below chance (0.286), with Effort, UnivFD and the DFDC winner.
- **It flags South Asian faces more often, like most detectors here.** At its overall equal-error threshold it flags 26% of real South Asian videos on the full FakeAVCeleb set, against 14% on average for the other four groups, and 38% of real Indian faces on HiDF against 16%. HiDF has only 90 real Indian clips.

## NPR: compression removes the trace it reads

NPR (Tan et al., CVPR 2024) detects generated images from the pixel pattern that up-sampling leaves. It was trained on ProGAN images and never saw a face swap. It is scored on the same 22 sets as Forensics Adapter.

- **It is at or below chance on most of them.** Nineteen of the 22 runs score 0.27 to 0.56. The other three are InDeepFake (0.633 on the full set, 0.627 on both quick shares). On the full set it catches 88% or more of the lip-sync clips but misses 48 to 85% of the face swaps.
- **The model isn't broken or reversed.** On 200 real and 200 fake images from each of two sets it was built for, it does well. Saving the same images as JPEG, even at high quality, takes the score to chance:

| Images | As published | JPEG quality 95 | JPEG quality 75 |
| --- | ---: | ---: | ---: |
| ProGAN | 1.000 | 0.462 | 0.462 |
| BigGAN | 0.931 | 0.481 | 0.498 |

- **So read its scores as a compression result.** Every video here is compressed, and so is nearly everything shared online. A low NPR score says nothing about how hard a set's fakes are. The check used JPEG, not video compression, and face crops are also resized, which disturbs the same pattern.
- **Below chance isn't a hidden signal.** On Counterfactual-Deepfake-Bench (0.270) and GenVideo-Val (0.306) it rates real videos as faker than generated ones. The real and generated clips come from different sources there, so this may be the sources rather than the fakes.

## Audio models on audio-visual sets

All eleven audio models are also scored on the audio-visual shares of FakeAVCeleb and InDeepFake. A clip counts as fake there if either track is, so a detector that only hears must miss a face swap over a real voice.

- **They catch the cloned voices.** On FakeAVCeleb the nine models other than the AASIST pair score 0.80 to 0.89 and miss at most 10% of the clips whose only fake part is the voice. On InDeepFake the four post-trained models miss at most 1% of the clips with cloned voices and score 0.74 to 0.75 overall.
- **Wav2Lip leaves a trace in the sound.** On FakeAVCeleb the same nine flag 54 to 78% of the Wav2Lip clips whose voice is genuine, but only 18 to 30% of the face swaps. The voice wasn't cloned in either, so they are probably hearing how Wav2Lip's files were saved.

## What the results can't say yet

- **South Asian lip-sync with cloned voices**, v1's focus: InDeepFake's Indian TTS with Wav2Lip is the first such set, and the video models catch it almost entirely, for reasons not settled yet ([InDeepFake](#indian-face-swaps-and-cloned-voices-indeepfake)). FakeAVCeleb's Wav2Lip and RTVC fakes are English and from 2021 ([FakeAVCeleb](#face-swaps-lip-sync-and-cloned-voices-fakeavceleb)). MAVOS-DD Hindi's are talking heads, face swaps, reenactment and voice conversion ([MAVOS-DD Hindi](#faces-and-talking-heads-mavos-dd-hindi)).
- **Sinhala.** Its only fakes are in MLAAD Sinhala, which the [shortcut probe](#the-shortcut-probe) separates by sample rate and bandwidth alone, so no Sinhala number counts yet.
- **In-the-wild South Asian audio.** We lack a verified regional sample of circulating speech with genuine comparisons. The [E7 protocol](evaluation.md#south-asian-recordings-in-circulation) sets out how to select and check it.
- **Demographics in audio.** These sets carry gender at most.

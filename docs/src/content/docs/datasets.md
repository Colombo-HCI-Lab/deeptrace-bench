---
title: "Datasets"
description: "Every dataset by how it is obtained: what one command fetches, what has a catch, which requests to send and who has to ask, and what changes how its numbers read"
---

Access terms change, so recheck the live page before depending on one. The configs (`configs/datasets/<id>.yaml`) are the source of truth, and `uv run scripts/setup_datasets.py --list` prints the current state. What each dataset contains, its languages, size and licence, what we hold of it, why it was picked and whether it is a cut candidate are in the [Dataset catalog](catalog.md#datasets); licence clauses that bind us beyond the licence name are in [Data policy](data_policy.md#licence-clauses-that-bind-us). Models are scored on [evalsets](method.md#key-terms) built from these ([Evaluation](evaluation.md#evalsets-not-datasets)).

## At a glance

| Access | Datasets | How |
| --- | --- | --- |
| Open, one command | Urdu (CSALT), BanglaFake, Bangla voices, IndicTTS challenge, IndicSynth, IndicSUPERB, OpenSLR Sinhala, HiDF, In-the-Wild, BD-GRF6, Counterfactual-Deepfake-Bench, GenVideo-Val (ModelScope) | [Getting the open ones](#getting-the-open-ones) |
| Open, with a catch | ASVspoof 2019 LA (slow server), SpeechFake (ModelScope, 125 GB at its peak), LRLspoof (one 462 GB tarball, deferred) | the table under [Getting the open ones](#getting-the-open-ones) |
| Open on Hugging Face, not fetched yet | TalkingHeadBench | as the open ones |
| Accept the terms on Hugging Face (anyone) | MAVOS-DD, MLAAD, Svarah | the same table |
| On request (a person has to ask) | FF++, Celeb-DF v2, Celeb-DF++, KoDF, DFDC, AV-Deepfake1M, FakeAVCeleb, InDeepFake, DeePhy, DF-Platter, ILLUSION, INDIFACE, HAV-DF, DeepFakeX, Deepfake-Eval-2024, Casual Conversations v2, IndieFake, SEA-Spoof | [Requests to send](#requests-to-send) |
| Dropped | IAV-DF (its only sample link is dead), Indic-CodecFake (no download anywhere) | |
| Pipeline tests | Mendeley Roop/Akool, UniDataPro | [Getting started](getting_started.md#the-pipeline-test-datasets) |

Gaps worth knowing:

- **South Asian video:** only MAVOS-DD's Hindi subset needs no request; it is MAVOS-DD's only South Asian language. Counterfactual-Deepfake-Bench is open but its "Indian" people are synthetic. Every other South Asian video set needs a request: HAV-DF (Hindi), DeepFakeX (Urdu, the only Urdu video found), ILLUSION (seven Indic languages in its real-world set) and the Indian sets. No Bangla, Sinhala, Nepali or Tamil face-video deepfake set was found.
- **Sinhala:** the only deepfake audio is MLAAD's 1,000 Edge-TTS clips, paired with OpenSLR's real speech: cross-corpus, so diagnostic only.
- **Nepali:** the only labelled real and fake is in the IndicTTS challenge set. LRLspoof has more Nepali fakes, but only inside its 462 GB tarball.

## Getting the open ones

```bash
uv run scripts/setup_datasets.py urdu_csalt banglafake bd_grf6 bangla_voices indictts_challenge hidf asvspoof2019_la in_the_wild openslr_sinhala indicsuperb
uv run scripts/setup_datasets.py indicsynth --languages hi bn ur
```

| Dataset | Catch |
| --- | --- |
| MLAAD, MAVOS-DD, Svarah | accept the terms at <https://huggingface.co/datasets/mueller91/MLAAD>, <https://huggingface.co/datasets/unibuc-cs/MAVOS-DD> and <https://huggingface.co/datasets/ai4bharat/Svarah>, put `HF_TOKEN` in `.env`, then run `setup_datasets.py mlaad` (or `mavos_dd_hi`). Svarah's builder is a stub until its schema can be read |
| ASVspoof 2019 LA | DataShare is slow (about 0.3 MB/s when last tried). Fetch with a resumable `curl -C -` into `datasets/asvspoof2019_la/LA.zip`; the setup script then checks and extracts it |
| SpeechFake | the multilingual fakes are one 116 GB zip split in three parts. A full fetch downloads them, keeps only the South Asian 8 GB and deletes the parts, then adds Common Voice's 21 GB zip, so it needs about 125 GB free at its peak. `--sample N` reads single clips by range requests instead |
| IndicSUPERB | can only be sampled from a full copy |
| OpenSLR Sinhala | one of its 16 zips is fetched |
| LRLspoof | one 462 GB tarball, so deferred |

To try a dataset before downloading it, `--sample N` fetches N real and N fake items into the smoke namespace ([Adding a dataset](adding_a_dataset.md#3-sample-it-then-build-the-manifest)).

## Requests to send

These need a person. Send them early: replies take days to months. Requests carry Oshan's own contact details, except KoDF and AV-Deepfake1M, which name Dr. Gamage. The first four (FF++, Celeb-DF v2, FakeAVCeleb, InDeepFake) were sent for the project with Oshan as applicant and Dr. Gamage as PI.

Where each request stands:

- **Granted and held:** FakeAVCeleb (`FakeAVCeleb_v1.2.zip`, 6.4 GB, arrived as a one-week Drive share), InDeepFake, Celeb-DF v2, Celeb-DF++ and Casual Conversations v2 (its download links expire around 2027-01-06). InDeepFake is `InDeepFake.zip` (33.2 GB, md5 `6b1c121f7be4f037df3af5445121bb3a`, 5,088 MP4s under `InDeepFake/Real/` and `InDeepFake/Fake/`), kept as the original zip. DiffSynFace (AI-generated face images from the same lab) arrived by mistake and is kept too.
- **Opened to Oshan's Hugging Face account `ivantha`:** AV-Deepfake1M, SEA-Spoof and INDIFACE, each copied whole into the private project Drive on 2026-12-10 (hash-checked against the Hub).
- **Waiting for a reply (all requested 2026-12-08):** KoDF, Deepfake-Eval-2024, IndieFake, HAV-DF, ILLUSION and DeepFakeX.
- **Joined, not downloaded yet:** DFDC, through Kaggle: Oshan's account accepted the competition rules, which unlocks the training set's 50 zips (about 470 GB) on its Data tab.
- **Not yet requested:** DeePhy and DF-Platter, whose licences both need UCSC's Director or Registrar to sign (both dataset pages say so, checked 2026-12-11). The request emails are drafted and need only the signed licence attached. On 2026-12-11 Oshan asked Dr. Dilrukshi whether to get that signature or drop the two (they are the only sets with skin tone, gender and age labels); she said to get the Director's signature, through Dr. Ajantha. Both blank forms are in the private project Drive (`datasets/deephy/`, `datasets/dfplatter/`), and Oshan emailed them to her for signing on 2026-12-12.
- **FF++:** granted the day the form went in (2026-11-26): the authors' email with the download script (`faceforensics_download_v4.py`) went to Oshan's UCSC address and was only found on 2026-12-11. Only server EU2 works (`--server EU2`). Its c23 videos (all eight sets, 9,431 files, 35.1 GB) were copied into the private project Drive on 2026-12-11; no builder yet.

**SEA-Spoof.** The Hindi and Tamil benchmarks pool the released train, validation and evaluation splits for frozen detectors. They use the supplied bonafide and spoof labels and group fakes by `source_model`. These are whole-language results, so compare them separately from results on the official evaluation split alone. Approved users can build the manifest with `uv run scripts/setup_datasets.py sea_spoof --manifest`.

**FaceForensics++.** Place the [official test split](https://github.com/ondyari/FaceForensics/blob/b952e41cba017eb37593c39e12bd884a934791e1/dataset/splits/test.json) at `splits/test.json` under the private `ffpp` dataset directory alongside the original c23 directory structure. Run `uv run scripts/setup_datasets.py ffpp --skip-download --manifest`. The builder checks the split hash and requires 140 YouTube originals plus 140 clips each for Deepfakes, Face2Face, FaceShifter, FaceSwap and NeuralTextures. Video scores on these 840 clips use a different denominator from four-method FF++ comparisons.

Where the data lives: every request-only dataset received so far (FakeAVCeleb, InDeepFake, Celeb-DF v2, DiffSynFace, since 2026-12-10 AV-Deepfake1M, SEA-Spoof and INDIFACE, and since 2026-12-11 FF++) is kept in Oshan's private project Drive (`datasets/<id>/`), the project's only copy, and the Mac's store keeps no datasets. Runs happen on SPARK, which fetches private Hugging Face mirrors with the project's `HF_TOKEN` (InDeepFake: `ivantha/indeepfake`, 67 uncompressed zips of about 500 MB). Public datasets are fetched again from their source when a local run needs them.

| Dataset                 | What to do                                                                                                       | Who                                                         |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| FF++                    | [Google Form](https://docs.google.com/forms/d/e/1FAIpQLSdRRR3L5zAv6tQ_CKxmK4W96tAab_pfBu2EKAgQbeDVhmXagg/viewform) (linked from <https://github.com/ondyari/FaceForensics>); they email a download script | any team member                                             |
| InDeepFake              | Fill in and sign the [access request form](https://github.com/user-attachments/files/21651935/InDeepFake_Access_Request_Form.pdf) (PDF linked from the repo README) and email it to ruchira@it.iiests.ac.in; academic institutions only | applicant, naming the PI                                    |
| FakeAVCeleb             | [Google Form](https://docs.google.com/forms/d/e/1FAIpQLSfPDd3oV0auqmmWEgCSaTEQ6CGpFeB-ozQJ35x-B_0Xjd93bw/viewform) (linked from <https://sites.google.com/view/fakeavcelebdash-lab/>); access comes as a Google Drive share | applicant with ethics approval or a faculty sponsor         |
| DeePhy, DF-Platter      | Sign the IAB Rubric licence and email it to databases@iab-rubric.org, one email per dataset                     | someone with legal authority: UCSC's Director or Registrar  |
| Deepfake-Eval-2024      | Request on its Hugging Face page with a link to prior deepfake-detection work                                    | any team member                                             |
| IndieFake               | Form on <https://indie-fake-dataset.netlify.app/>                                                                | any team member                                             |
| Celeb-DF v2             | [Google Form](https://docs.google.com/forms/d/e/1FAIpQLScoXint8ndZXyJi2Rcy4MvDHkkZLyBFKN43lTeyiG88wrG0rA/viewform) (linked from <https://github.com/yuezunli/celeb-deepfakeforensics>) | any team member                                             |
| Casual Conversations v2 | Request on <https://ai.meta.com/datasets/casual-conversations-v2-dataset/> and accept Meta's licence             | any team member                                             |
| HAV-DF                  | Email the BML Munjal University authors (addresses in the paper, arXiv 2411.15457); ask for the release behind the splits later papers report. Emailed 2026-12-08, no reply yet | any team member |
| DeepFakeX               | Request access on <https://zenodo.org/records/14202454> with a research purpose                                  | any team member                                             |
| ILLUSION                | Email IAB Rubric at databases@iab-rubric.org: its page publishes no licence form, and its mail link has a typo. Emailed 2026-12-08, asking for the licence, whether Set D (real-world, Indic languages) can come alone and whether the HEC Lausanne cluster is allowed; awaiting a reply | any team member; a licence, if one is needed, probably UCSC's Director or Registrar |
| INDIFACE                | Fill in the form on <https://huggingface.co/datasets/kartik060702/INDIFACE> (approved automatically) | any team member |
| KoDF                    | [Google Form](https://forms.gle/shMTScF3yBCiVnTe7) (linked from <https://deepbrainai-research.github.io/kodf/>); after approval they send a time-limited Google Drive link | applicant, naming a supervisor |
| Celeb-DF++              | Request form linked from <https://github.com/OUC-VAS/Celeb-DF-PP>                                                | any team member                                             |
| AV-Deepfake1M           | Submit the [registration form](https://deepfakes1m.github.io/2024/registration), email the signed EULA to deepfakes1mchallenge@gmail.com, then request access on [Hugging Face](https://huggingface.co/datasets/ControlNet/AV-Deepfake1M), which the authors review by hand | any team member, who signs the EULA |
| DFDC                    | Join the [Kaggle competition](https://www.kaggle.com/competitions/deepfake-detection-challenge/data) and accept its rules (done), or download from AWS (needs an AWS account). The rules forbid passing the data to anyone who hasn't accepted them, so each person who needs it joins on Kaggle | any team member |
| SEA-Spoof               | Email the authors (wu_jinyang@a-star.edu.sg, imcc.sg@gmail.com), then submit the form on <https://huggingface.co/datasets/Jack-ppkdczgx/SEA-Spoof>. Both done, and the Hugging Face request is approved. Ask them before anyone else gets a copy (no sharing with unapproved users) | an applicant at an academic institution |

- **FakeAVCeleb:** requests without ethics (IRB) approval are rejected; complete ones got access within days, says a maintainer (GitHub issue 13), though others report months. The form has no ethics field, so state the approval, or the faculty sponsor, in the purpose. It asks for an official email, the supervisor's name and email, a Gmail address to share the Google Drive folder with, and a purpose of at least 100 words. The Drive access expires after one week, so download as soon as it arrives. Don't use the unofficial Hugging Face mirrors.
- **FF++:** its download server was reported down once; it answers now, but no download was tested. The form asks for an email, name, affiliation, the supervisor's name and email, and a purpose, and the applicant ticks agreement to the terms of use.
- **Celeb-DF v2:** the form has no email field and records the Google account it is filled in from, so sign in with the account that should get the reply, or put the academic email in the purpose. It also asks for city, country, the dataset version and a typed signature. Submitting it shows the Google Drive and Baidu download links at once, with no review; keep those links out of this repo. The Drive file often hits Google's "too many users" download limit; downloading it through a signed-in account (`rclone backend copyid` with the file id) still worked. The project's copy is in Oshan's private project Drive (`datasets/celeb_df_v2/`), and SPARK fetches it from a private Hugging Face mirror.
- **Celeb-DF++:** access came at once. The preferred form is on Tencent WeSurvey and asks for an academic email, name, affiliation, city, country, a purpose, a webpage and a signature drawn on screen. Submitting it showed the Baidu and OneDrive links with no review, although the form says they are emailed; keep those links out of this repo (they are in Oshan's private project Drive, `datasets/celeb_df_pp/`). The terms bind the signer's institution too and forbid copying the videos or derived data, so settle that before mirroring them. Not downloaded yet.
- **InDeepFake:** the form asks for the applicant's and the PI's names and emails, the affiliation, a purpose, a ticked agreement, a date and a signature.
- **AV-Deepfake1M:** the Hugging Face repo `ControlNet/AV-Deepfake1M` is open to Oshan's account. About 404 GB. The EULA bans redistribution without the licensors' written approval, so ask them before mirroring it, and it passes on VoxCeleb2's terms. The Hugging Face gate also asks for agreement to a terms file that can't be read before access. AV-Deepfake1M++ is a separate request with its own 2025 form and EULA.
- **INDIFACE:** a gated Hugging Face repo, `kartik060702/INDIFACE` (CC BY-NC 4.0, about 21.6 GB). Its form approves access at once, and Oshan's account has it. The terms: non-commercial research or education only, no redistribution (point others to the page), don't identify the people, cite the paper.
- **DF-Platter and DeePhy:** read [Data policy](data_policy.md#sharing-across-institutions) first: the licence covers only the signing institution, and the team spans more than one.
- **KoDF:** submitted 2026-12-08 (applicant Oshan, supervisor Dr. Dilrukshi Gamage), reply pending. The terms allow non-commercial research only, make the applicant and institution indemnify DeepBrain AI, require colleagues to agree to the terms before they get access, and forbid copying or distributing any part of the data or anything derived from it, so settle that with kodf@deepbrainai.io before making the usual Drive copy or Hugging Face mirror. Current releases are cropped to the face, re-encoded (H.264, CRF 23) and leave out the adversarially perturbed videos.

When a copy arrives, put it in the shared store and link it in:

```bash
uv run scripts/setup_datasets.py fakeavceleb --from /path/to/FakeAVCeleb_v1.2
```

## Notes per dataset

Only what changes how a number should be read; configs hold the rest, and [Results](results.md#the-datasets) gives the real and fake counts of every scored set.

| Dataset | Note |
| --- | --- |
| Urdu (CSALT) | 17 speakers. The team Doc's 35k clips is wrong for this release |
| BanglaFake | Counts differ from the README's. The evalset keeps the sust and mozilla sub-corpora, where every fake has a real twin, and drops news (1,000 real, no fakes). Mozilla is Common Voice, which XLS-R saw in pretraining, so those models get `source_overlap` |
| BD-GRF6 | 13,566 clips; no generator or speakers named. Third-gender real clips are MP3 and female fakes WAV, so file format may give the label away. Treated as cross-corpus until every class is checked on the full download |
| IndicTTS challenge | One female and one male voice per language, generator unnamed. Its English rows include LJSpeech and LibriSpeech |
| IndicSynth | Made from IndicSUPERB speakers (with XTTS-v2, VITS and FreeVC24), so its evalsets pair the two by speaker as [same-corpus](method.md#key-terms). Scored as a seeded sample of fakes ([Results](results.md#the-datasets)) |
| MLAAD, SpeechFake | MLAAD is fake only and SpeechFake has no real speech in four of its five languages, so their evalsets take real speech from another corpus; SpeechFake's Hindi fakes share no recordings with its Common Voice reals. All are [cross-corpus](method.md#key-terms) ([Results](results.md#the-datasets)), and the [shortcut probe](results.md#the-shortcut-probe) shows what that costs |
| HiDF | Clips of about 3 s; "Indian" covers 90 base videos. They are 512 px face crops, found only with the detector's padded retry ([Evaluation](evaluation.md#preprocessing)) |
| MAVOS-DD (Hindi) | Labels are per track, so its three evalsets count the same clips differently ([Results](results.md#the-datasets)) |
| The requests | FakeAVCeleb: South Asian against four other ethnic groups. DF-Platter and DeePhy: skin tone, gender and age labels (DF-Platter scored as a stratified sample). SEA-Spoof: ten named generators, commercial ones included. Casual Conversations v2 and Svarah: false-positive rates on real Indian faces and voices |

## Checked but not added

| Why not | Datasets |
| --- | --- |
| Fake only or unknown provenance | `satwc-reddy/indian-language-deepfake-speech` (Telugu, Tamil, Malayalam, Konkani; worth adding with IndicSUPERB reals if Telugu or Konkani voice conversion matters); a Nepali set with no README or licence |
| Not downloadable | MLADDC and IndicFake (TMLR 2025) aren't released; HAV-DF's Kaggle page is gone (it is now on request, above) |
| Real references only | FairFace ("Indian" faces), FLEURS (AntiDeepfake trained on it), IndicVoices-R (gated, about 1 TB) |
| No South Asian class | AI-Face, DeepSpeak (v2 is US residents only); PolyGlotFake (no Indic language) |
| Images only, or no demographics | FairFD and RWFS (images); DF40, WildDeepfake and RedFace (no demographic labels) |

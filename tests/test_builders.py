"""Dataset builders read their layouts (invented names; no real files)."""

from __future__ import annotations

import pandas as pd
import pytest

from deeptrace_bench.datasets import (
    asvspoof2019_la,
    banglafake,
    celeb_df_v2,
    deepfake_eval_2024,
    in_the_wild,
    mavos_dd_de,
    mavos_dd_hi,
    mendeley_roop_akool,
    mlaad,
    openslr_sinhala,
    unidatapro_videos,
    urdu_csalt,
)
from deeptrace_bench.manifest import validate_manifest


def _tree(root, paths):
    for rel in paths:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"x")


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("deepfake_dataset/real/7.mp4_frame_1_face_0.jpg", "real"),
        ("deepfake_dataset/deepfake/PersonA_Vid-1_Tech-2_frame_3_face_0.jpg", "fake"),
        ("__MACOSX/deepfake_dataset/real/._7.mp4_frame_1_face_0.jpg", None),
        ("deepfake_dataset/real/.DS_Store", None),
        ("deepfake_dataset/notes.txt", None),
    ],
)
def test_mendeley_labels(path, label):
    assert mendeley_roop_akool.label_from_path(path) == label


def test_mendeley_manifest(tmp_path):
    _tree(
        tmp_path,
        [
            "deepfake_dataset/real/7.mp4_frame_1_face_0.jpg",
            "deepfake_dataset/real/male_male_2.mp4_frame_3_face_0.jpg",
            "deepfake_dataset/deepfake/PersonA_Vid-1_Tech-2_frame_3_face_0.jpg",
            "deepfake_dataset/deepfake/PersonB_4_Tech-01.mp4_frame_9_face_0.jpg",
            "__MACOSX/deepfake_dataset/real/._7.mp4_frame_1_face_0.jpg",
            ".sample.json",
        ],
    )
    df = mendeley_roop_akool.build_manifest(tmp_path)
    validate_manifest(df, "mendeley_roop_akool")
    assert len(df) == 4 and set(df["modality"]) == {"image"}
    fakes = df[df["label"] == "fake"].set_index("rel_path")["method"]
    assert sorted(fakes) == ["tech_1", "tech_2"]
    assert "mendeley_roop_akool/real/7.mp4_frame_1_face_0" in set(df["item_id"])


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("video/1.mp4", "real"),
        ("video/5.MOV", "real"),
        ("deepfake/5.mov", "fake"),
        ("image/1.jpg", None),
        ("DeepFake Videos Dataset.csv", None),
    ],
)
def test_unidatapro_labels(path, label):
    assert unidatapro_videos.label_from_path(path) == label


def test_unidatapro_manifest(tmp_path):
    _tree(tmp_path, ["video/1.mp4", "video/5.MOV", "deepfake/5.mov", "image/1.jpg", "meta.csv"])
    df = unidatapro_videos.build_manifest(tmp_path)
    validate_manifest(df, "unidatapro_videos")
    assert sorted(df["item_id"]) == [
        "unidatapro_videos/deepfake/5",
        "unidatapro_videos/video/1",
        "unidatapro_videos/video/5",
    ]


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("Bonafide/Speaker_01/Part 1/7.wav", "real"),
        ("Spoofed_TTS/Speaker_01/7.wav", "fake"),
        ("Spoofed_Tacotron/Speaker_02/9.wav", "fake"),
        ("README.md", None),
        ("Other/Speaker_01/7.wav", None),
    ],
)
def test_urdu_labels(path, label):
    assert urdu_csalt.label_from_path(path) == label


def test_urdu_manifest(tmp_path):
    _tree(
        tmp_path,
        [
            "Bonafide/Speaker_01/Part 1/7.wav",
            "Bonafide/Speaker_01/Part 2/7.wav",
            "Spoofed_TTS/Speaker_01/7.wav",
            "Spoofed_Tacotron/Speaker_02/9.wav",
            "README.md",
            ".sample.json",
        ],
    )
    df = urdu_csalt.build_manifest(tmp_path)
    validate_manifest(df, "urdu_csalt")
    assert len(df) == 4 and set(df["language"]) == {"ur"}
    # The same file name recurs across parts, so the part stays in the id.
    assert df["item_id"].is_unique
    by_path = df.set_index("rel_path")
    assert by_path.loc["Spoofed_TTS/Speaker_01/7.wav", "method"] == "vits"
    assert by_path.loc["Spoofed_Tacotron/Speaker_02/9.wav", "method"] == "tacotron"
    assert by_path.loc["Bonafide/Speaker_01/Part 2/7.wav", "subject_id"] == "Speaker_01"


_ITW_META = "\n".join(
    [
        "file,speaker,label",
        "1.wav,Speaker A,bona-fide",
        "2.wav,Speaker A,spoof",
        "3.wav,Speaker B,spoof",
    ]
)


def test_in_the_wild_labels_come_from_its_metadata():
    labels = in_the_wild.labels_from_metadata({in_the_wild.META: _ITW_META.encode()})
    assert labels == {
        "release_in_the_wild/1.wav": "real",
        "release_in_the_wild/2.wav": "fake",
        "release_in_the_wild/3.wav": "fake",
    }


def test_in_the_wild_manifest_covers_only_files_present(tmp_path):
    _tree(tmp_path, ["release_in_the_wild/1.wav", "release_in_the_wild/3.wav", ".sample.json"])
    (tmp_path / in_the_wild.META).write_text(_ITW_META)
    df = in_the_wild.build_manifest(tmp_path)
    validate_manifest(df, "in_the_wild")
    assert sorted(df["label"]) == ["fake", "real"]
    assert set(df["subject_id"]) == {"Speaker A", "Speaker B"}


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("final_data/deepfake_data_sust/real_wav/01001.wav", "real"),
        ("final_data/deepfake_data_mozilla/deepfake_wav/common_voice_s2_7.wav", "fake"),
        ("final_data/deepfake_data_news/real_wav/3.wav", "real"),
        ("final_data/deepfake_data_news/metadata.csv", None),
    ],
)
def test_banglafake_labels(path, label):
    assert banglafake.label_from_path(path) == label


def test_banglafake_manifest(tmp_path):
    _tree(
        tmp_path,
        [
            "final_data/deepfake_data_sust/real_wav/01001.wav",
            "final_data/deepfake_data_sust/deepfake_wav/10001.wav",
            "final_data/deepfake_data_mozilla/real_wav/common_voice_s2_7.wav",
            "final_data/deepfake_data_mozilla/deepfake_wav/common_voice_s2_7.wav",
            "final_data/deepfake_data_news/real_wav/3.wav",
        ],
    )
    df = banglafake.build_manifest(tmp_path)
    validate_manifest(df, "banglafake")
    assert len(df) == 5 and df["item_id"].is_unique
    assert set(df["g_subcorpus"]) == {"sust", "mozilla", "news"}
    mozilla = df[df["g_subcorpus"] == "mozilla"]
    assert set(mozilla["subject_id"]) == {"mozilla_s2"}
    assert df.loc[df["label"] == "fake", "method"].eq("vits").all()


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("fake/si/Edge-TTS/story_01_f000001.wav", "fake"),
        ("fake/hi/tts_models_hi_x/story_02_f000002.wav", "fake"),
        ("fake/si/Edge-TTS/meta.csv", None),
        ("README.md", None),
    ],
)
def test_mlaad_labels(path, label):
    assert mlaad.label_from_path(path) == label


def test_mlaad_manifest(tmp_path):
    _tree(
        tmp_path,
        [
            "fake/si/Edge-TTS/story_01_f000001.wav",
            "fake/hi/tts_models_hi_x/story_02_f000002.wav",
            "fake/si/Edge-TTS/meta.csv",
        ],
    )
    df = mlaad.build_manifest(tmp_path)
    validate_manifest(df, "mlaad")
    assert set(df["label"]) == {"fake"}
    assert dict(zip(df["language"], df["method"], strict=True)) == {
        "si": "edge-tts",
        "hi": "tts_models_hi_x",
    }


def test_openslr_sinhala_manifest(tmp_path):
    _tree(
        tmp_path,
        ["asr_sinhala/data/00/00aa.flac", "asr_sinhala/data/0b/0bcd.flac", "asr_sinhala/LICENSE"],
    )
    (tmp_path / "asr_sinhala/utt_spk_text.tsv").write_text(
        '00aa\tspk1\t"opens a quote\n0bcd\tspk2\ttext\n'
    )
    assert openslr_sinhala.label_from_path("asr_sinhala/data/00/00aa.flac") == "real"
    assert openslr_sinhala.label_from_path("asr_sinhala/LICENSE") is None
    df = openslr_sinhala.build_manifest(tmp_path)
    validate_manifest(df, "openslr_sinhala")
    assert set(df["label"]) == {"real"} and set(df["language"]) == {"si"}
    assert set(df["subject_id"]) == {"spk1", "spk2"}


_PROTOCOLS = "LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{}.txt"


def _asvspoof_protocols() -> dict[str, bytes]:
    return {
        _PROTOCOLS.format(
            "train.trn"
        ): b"LA_0001 LA_T_1 - - bonafide\nLA_0001 LA_T_2 - A01 spoof\n",
        _PROTOCOLS.format("dev.trl"): b"",
        _PROTOCOLS.format("eval.trl"): b"LA_0002 LA_E_3 - A17 spoof\n",
    }


def test_asvspoof_labels_come_from_its_protocols():
    labels = asvspoof2019_la.labels_from_metadata(_asvspoof_protocols())
    assert labels == {
        "LA/ASVspoof2019_LA_train/flac/LA_T_1.flac": "real",
        "LA/ASVspoof2019_LA_train/flac/LA_T_2.flac": "fake",
        "LA/ASVspoof2019_LA_eval/flac/LA_E_3.flac": "fake",
    }


def test_asvspoof_manifest(tmp_path):
    for name, text in _asvspoof_protocols().items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(text)
    _tree(
        tmp_path,
        ["LA/ASVspoof2019_LA_train/flac/LA_T_1.flac", "LA/ASVspoof2019_LA_eval/flac/LA_E_3.flac"],
    )
    df = asvspoof2019_la.build_manifest(tmp_path)
    validate_manifest(df, "asvspoof2019_la")
    rows = df.set_index("split")
    assert rows.loc["train", "label"] == "real" and pd.isna(rows.loc["train", "method"])
    assert rows.loc["eval", "method"] == "A17" and rows.loc["eval", "method_family"] == "vc"
    assert rows.loc["eval", "subject_id"] == "LA_0002"


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("hindi/real/0001-aa.mp4", "real"),
        ("hindi/knnvc/0002-bb.mp4", "fake"),
        ("hindi/inswapper/0003-cc.mp4", "fake"),
        ("english/real/0004-dd.mp4", None),
        ("hindi/unknown_method/0005-ee.mp4", None),
    ],
)
def test_mavos_labels(path, label):
    assert mavos_dd_hi.label_from_path(path) == label


def test_mavos_manifest_labels_each_track(tmp_path):
    _tree(
        tmp_path,
        [
            "hindi/real/0001-aa.mp4",
            "hindi/knnvc/0002-bb.mp4",
            "hindi/inswapper/0003-cc.mp4",
            "hindi/liveportrait/0004-dd.mp4",
        ],
    )
    df = mavos_dd_hi.build_manifest(tmp_path)
    validate_manifest(df, "mavos_dd_hi")
    tracks = df.set_index("method")[["label_video", "label_audio"]]
    # Voice conversion leaves the video real; nobody has checked a face swap's audio yet.
    assert tracks.loc["knnvc"].tolist() == ["real", "fake"]
    assert tracks.loc["inswapper", "label_video"] == "fake"
    assert pd.isna(tracks.loc["inswapper", "label_audio"])
    assert set(df["language"]) == {"hi"} and set(df["modality"]) == {"audio_video"}


def test_mavos_german_shares_the_hindi_labels(tmp_path):
    _tree(
        tmp_path,
        [
            "german/real/0001-aa.mp4",
            "german/freevc/0002-bb.mp4",
            "german/sonic/0003-cc.mp4",
            "hindi/real/0004-dd.mp4",
        ],
    )
    df = mavos_dd_de.build_manifest(tmp_path)
    validate_manifest(df, "mavos_dd_de")
    assert len(df) == 3 and set(df["language"]) == {"de"}
    tracks = df.set_index("method")[["label_video", "label_audio"]]
    # freevc, like knnvc, changes only the voice.
    assert tracks.loc["freevc"].tolist() == ["real", "fake"]
    assert tracks.loc["sonic", "label_video"] == "fake"
    assert mavos_dd_hi.label_from_path("hindi/freevc/0005-ee.mp4") is None
    assert mavos_dd_de.label_from_path("hindi/real/0004-dd.mp4") is None


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("Celeb-real/id0_0001.mp4", "real"),
        ("YouTube-real/00001.mp4", "real"),
        ("Celeb-synthesis/id0_id1_0001.mp4", "fake"),
        ("List_of_testing_videos.txt", None),
    ],
)
def test_celeb_df_labels(path, label):
    assert celeb_df_v2.label_from_path(path) == label


def test_celeb_df_marks_the_official_test_list(tmp_path):
    _tree(tmp_path, ["Celeb-real/id0_0001.mp4", "Celeb-synthesis/id0_id1_0001.mp4"])
    (tmp_path / "List_of_testing_videos.txt").write_text("1 Celeb-real/id0_0001.mp4\n")
    df = celeb_df_v2.build_manifest(tmp_path)
    validate_manifest(df, "celeb_df_v2")
    assert df.set_index("rel_path")["split"].to_dict() == {
        "Celeb-real/id0_0001.mp4": "test",
        "Celeb-synthesis/id0_id1_0001.mp4": "train",
    }


def _parquet(path, columns: dict, row_group_size: int = 2):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path, row_group_size=row_group_size)


def _wav(tag: int) -> dict:
    return {"bytes": b"RIFF" + bytes([tag]) * 8, "path": None}


def test_indicsynth_manifest_writes_audio_and_reads_speakers(tmp_path):
    from deeptrace_bench.datasets import indicsynth

    _parquet(
        tmp_path / "Hindi" / "train-00000-of-00002.parquet",
        {
            "audio": [_wav(1), _wav(2), _wav(3)],
            "Generative Model": ["xtts_v2", "freevc24", "vits"],
            "Target Speaker ID": [11, 12, 13],
            "Source Speaker_ID": [None, 21.0, None],
            "Gender": ["Female", "Male", "Female"],
        },
    )
    df = indicsynth.build_manifest(tmp_path)
    validate_manifest(df, "indicsynth")
    assert list(df.label) == ["fake"] * 3
    assert list(df.method_family) == ["tts", "vc", "tts"]
    vc = df[df.method == "freevc24"].iloc[0]
    assert (vc.subject_id, vc.source_subject_id, vc.g_gender, vc.language) == (
        "12",
        "21",
        "male",
        "hi",
    )
    assert (tmp_path / vc.rel_path).read_bytes() == _wav(2)["bytes"]
    assert vc.item_id == "indicsynth/Hindi/train-00000-of-00002/1"
    assert set(df.split) == {"sample"}  # under the cap, every row is drawn


def test_indicsynth_writes_only_the_sampled_rows_audio(tmp_path, monkeypatch):
    from deeptrace_bench.datasets import indicsynth

    capped = indicsynth.mark_sample
    monkeypatch.setattr(indicsynth, "mark_sample", lambda df: capped(df, per_generator=2))
    for shard in range(2):
        _parquet(
            tmp_path / "Hindi" / f"train-0000{shard}-of-00002.parquet",
            {
                "audio": [_wav(10 * shard + i) for i in range(4)],
                "Generative Model": ["vits"] * 4,
                "Target Speaker ID": [11] * 4,
                "Source Speaker_ID": [None] * 4,
                "Gender": ["Female"] * 4,
            },
        )
    df = indicsynth.build_manifest(tmp_path)
    validate_manifest(df, "indicsynth")
    assert (df.split == "sample").sum() == 2
    for row in df.itertuples():
        path = tmp_path / row.rel_path
        assert path.exists() == (row.split == "sample")
        if path.exists():
            shard, number = row.item_id.split("/")[-2:]
            assert path.read_bytes() == _wav(10 * int(shard[6:11]) + int(number))["bytes"]


def test_indicsynth_sample_is_capped_per_generator_and_seeded():
    from deeptrace_bench.datasets import indicsynth

    df = pd.DataFrame(
        {
            "item_id": [f"indicsynth/Hindi/s/{i}" for i in range(30)],
            "language": ["hi"] * 30,
            "method": ["vits"] * 20 + ["freevc24"] * 10,
            "split": ["train"] * 30,
        }
    )
    first = indicsynth.mark_sample(df, per_generator=4)
    again = indicsynth.mark_sample(df.sample(frac=1, random_state=1), per_generator=4)
    assert first[first.split == "sample"].groupby("method").size().to_dict() == {
        "freevc24": 4,
        "vits": 4,
    }
    assert set(first.item_id[first.split == "sample"]) == set(
        again.item_id[again.split == "sample"]
    )


def test_indictts_challenge_labels_and_skips_the_unlabelled(tmp_path):
    from deeptrace_bench.datasets import indictts_challenge

    _parquet(
        tmp_path / "data" / "train-00000-of-00001.parquet",
        {
            "id": ["NEP_F_HAPPY_00001", "NEP_M_SAD_00002", "en_f_lj_LJ000-0001", "XX_F_Y_1"],
            "language": ["Nepali", "Nepali", "English", "Nepali"],
            "is_tts": [1, 0, 0, -1],
            "text": ["a", "b", "c", "d"],
            "audio": [_wav(1), _wav(2), _wav(3), _wav(4)],
        },
    )
    df = indictts_challenge.build_manifest(tmp_path)
    validate_manifest(df, "indictts_challenge")
    assert list(df.label) == ["fake", "real", "real"]  # is_tts -1 is no item
    assert list(df.language) == ["ne", "ne", "en"]
    assert list(df.subject_id) == ["NEP_F", "NEP_M", "EN_F"]
    assert list(df.g_gender) == ["female", "male", "female"]


def test_a_sampled_shard_keeps_full_shard_row_numbers(tmp_path):
    from deeptrace_bench.datasets import indictts_challenge

    _parquet(
        tmp_path / "data" / "train-00000-of-00001.parquet",
        {
            "id": ["TAM_F_X_1"],
            "language": ["Tamil"],
            "is_tts": [1],
            "audio": [_wav(9)],
            "__source_row": [417],
        },
    )
    df = indictts_challenge.build_manifest(tmp_path)
    assert df.item_id.tolist() == ["indictts_challenge/train-00000-of-00001/417"]


def test_bd_grf6_extracts_class_zips_and_labels_by_gender(tmp_path):
    import io
    import zipfile

    from deeptrace_bench.datasets import bd_grf6

    def inner(name: str, files: list[str]) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for f in files:
                zf.writestr(f"{name}/{f}", b"RIFF")
        return buf.getvalue()

    outer = tmp_path / "Real and Fake"
    outer.mkdir()
    (outer / "Femail Fake.zip").write_bytes(inner("Femail Fake", ["F1.wav", "F2.wav"]))
    (outer / "Third Gender Real.zip").write_bytes(inner("Third Gender Real", ["T1.mp3"]))
    df = bd_grf6.build_manifest(tmp_path)
    validate_manifest(df, "bd_grf6")
    assert sorted(zip(df.label, df.g_gender, strict=True)) == [
        ("fake", "female"),
        ("fake", "female"),
        ("real", "third_gender"),
    ]
    assert (outer / ".extracted-Femail Fake.zip").exists()
    assert len(bd_grf6.build_manifest(tmp_path)) == 3  # a rebuild doesn't extract again


@pytest.mark.parametrize(
    ("member", "label"),
    [
        ("Real and Fake/Male Real.zip", "real"),
        ("Real and Fake/Third Gender Fake.zip", "fake"),
        ("Real and Fake/readme.zip", None),
        ("Real and Fake/Male Real/M3.wav", None),
    ],
)
def test_bd_grf6_nested_zip_labels(member, label):
    from deeptrace_bench.datasets import bd_grf6

    assert bd_grf6.nested_zip_label(member) == label


def test_hidf_labels_fakes_by_the_face_on_screen(tmp_path):
    from deeptrace_bench.datasets import hidf

    _tree(tmp_path, ["Real-vid/c0001.mp4", "Fake-vid/c0001_f0009.mp4", "Fake-img/x.jpg"])
    (tmp_path / "metadata.csv").write_text(
        "ID,Img/Vid,Base/Swap,Race,Gender,Age\n"
        "c0001,Vid,Base,White,Male,Adult\n"
        'c0001,Img,"Base, Swap",Latino,Female,Adult\n'  # another person: images are separate
        "f0009,Img,Swap,Indian ,Female ,Elderly\n"
    )
    df = hidf.build_manifest(tmp_path).set_index("label")
    validate_manifest(df.reset_index(), "hidf")
    assert (df.loc["real", "g_race"], df.loc["real", "g_gender"]) == ("white", "male")
    assert (df.loc["fake", "g_race"], df.loc["fake", "g_age"]) == ("indian", "elderly")
    assert (df.loc["fake", "subject_id"], df.loc["fake", "source_subject_id"]) == ("c0001", "f0009")


def test_counterfactual_bench_reads_cell_and_qc_split(tmp_path):
    from deeptrace_bench.datasets import counterfactual_deepfake_bench as cfdb

    clip = "synthetic/wan22/indian_f_60+/wan22__indian__f__60+__g003.mp4"
    _tree(tmp_path, [clip, clip.replace(".mp4", ".json"), "synthetic/ltx23/white_m_18-29/a.mp4"])
    (tmp_path / "metadata.csv").write_text(
        "file_name,model,race,gender,age_band,lighting,duration_s,primary\n"
        f"{clip},wan22,indian,f,60+,backlit,6.06,0\n"
    )
    df = cfdb.build_manifest(tmp_path)
    validate_manifest(df, "counterfactual_deepfake_bench")
    assert len(df) == 2  # the JSON sidecar is no item
    row = df.set_index("rel_path").loc[clip]
    assert (row["method"], row["g_race"], row["g_gender"], row["g_age"]) == (
        "wan22",
        "indian",
        "female",
        "60+",
    )
    assert row["split"] == "excluded"
    assert pd.isna(df.set_index("method").loc["ltx23", "g_race"])  # no metadata row: null
    assert cfdb.sample_stratum(clip) == "wan22/indian"


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("Title/Dataset/S10F03/Real/1.wav", "real"),
        ("Title/Dataset/S12M05/Fake/30.wav", "fake"),
        ("Title/Dataset/notes/Fake/1.wav", None),
        ("Title/Dataset/S10F03/Real/1.txt", None),
    ],
)
def test_bangla_voices_labels(path, label):
    from deeptrace_bench.datasets import bangla_voices

    assert bangla_voices.label_from_path(path) == label


def test_bangla_voices_manifest(tmp_path):
    from deeptrace_bench.datasets import bangla_voices

    _tree(
        tmp_path,
        ["T/Dataset/S1F02/Real/1.wav", "T/Dataset/S1F02/Fake/1.wav", "T/Dataset/S2M01/Fake/4.wav"],
    )
    df = bangla_voices.build_manifest(tmp_path)
    validate_manifest(df, "bangla_voices")
    assert sorted(df.item_id) == [
        "bangla_voices/S1F02/fake/1",
        "bangla_voices/S1F02/real/1",
        "bangla_voices/S2M01/fake/4",
    ]
    assert set(zip(df.subject_id, df.g_gender, strict=True)) == {
        ("S1F02", "female"),
        ("S2M01", "male"),
    }


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("kb_data_clean_m4a/hindi/test_known/audio/111-22-f.m4a", "real"),
        ("kb_data_clean_m4a/urdu/test_unknown/audio/333-4-m.m4a", "real"),
        ("kb_data_clean_m4a/hindi/test_known/audio/notes.txt", None),
        ("kb_data_clean_m4a/klingon/test_known/audio/1-2-f.m4a", None),
        ("testkn_audio.tar", None),
    ],
)
def test_indicsuperb_labels(path, label):
    from deeptrace_bench.datasets import indicsuperb

    assert indicsuperb.label_from_path(path) == label


def test_indicsuperb_manifest_reads_speaker_and_gender(tmp_path):
    from deeptrace_bench.datasets import indicsuperb

    _tree(tmp_path, ["kb_data_clean_m4a/hindi/test_known/audio/111-22-f.m4a", "testkn_audio.tar"])
    df = indicsuperb.build_manifest(tmp_path)
    validate_manifest(df, "indicsuperb")
    row = df.iloc[0]
    assert (row.language, row.subject_id, row.g_gender, row.split) == (
        "hi",
        "22",
        "female",
        "test_known",
    )


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("MD/EdgeTTS/hi/hi-IN-SwaraNeural/hi-IN-SwaraNeural_1.wav", "fake"),
        ("MD/SeedVC/hi/103_1_common_voice_hi_2.wav", "fake"),
        ("MD/EdgeTTS/fr/fr-FR-X/fr_1.wav", None),
        ("CommonVoice/hi/train/a.wav", "real"),
        ("Real/CommonVoice/hi/test/a.wav", "real"),
        ("CommonVoice/en/test/a.wav", None),
    ],
)
def test_speechfake_labels(path, label):
    from deeptrace_bench.datasets import speechfake

    assert speechfake.label_from_path(path) == label


def test_speechfake_manifest(tmp_path):
    from deeptrace_bench.datasets import speechfake

    _tree(
        tmp_path,
        [
            "MD/EdgeTTS/bn/bn-IN-X/bn_1.wav",
            "MD/SeedVC/hi/103_1_common_voice_hi_2.wav",
            "CommonVoice/hi/train/a.wav",
        ],
    )
    df = speechfake.build_manifest(tmp_path).set_index("method", drop=False)
    validate_manifest(df.reset_index(drop=True), "speechfake")
    assert df.loc["EdgeTTS", "subject_id"] == "bn-IN-X"
    assert df.loc["SeedVC", "method_family"] == "vc"
    assert sorted(df.label) == ["fake", "fake", "real"]


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("RealVideo-RealAudio/Asian (South)/women/id00001/00010.mp4", "real"),
        ("RealVideo-FakeAudio/African/men/id00002/00010_fake.mp4", "fake"),
        ("FakeVideo-RealAudio/Asian (East)/men/id00003/00010_id00004_faceswap.mp4", "fake"),
        ("FakeVideo-FakeAudio/Asian (South)/women/id00001/00010_text.txt", None),
        ("Other/Asian (South)/women/id00001/00010.mp4", None),
    ],
)
def test_fakeavceleb_labels(path, label):
    from deeptrace_bench.datasets import fakeavceleb

    assert fakeavceleb.label_from_path(path) == label


def test_fakeavceleb_labels_each_track_and_reads_the_shifted_metadata(tmp_path):
    from deeptrace_bench.datasets import fakeavceleb

    real = "RealVideo-RealAudio/Asian (South)/women/id07689/00028.mp4"
    voice = "RealVideo-FakeAudio/Asian (South)/women/id07689/00028_fake.mp4"
    both = "FakeVideo-FakeAudio/Asian (South)/women/id07689/00028_id07686_wavtolip.mp4"
    _tree(tmp_path, [real, voice, both, real.replace(".mp4", "_text.txt")])
    # the real file's header: "path" holds the name, the unnamed last column the folder
    folder = "FakeAVCeleb/{}/Asian (South)/women/id07689"
    row = "id07689,{},-,{},{},{},Asian (South),women,{},{}\n"
    (tmp_path / "meta_data.csv").write_text(
        "source,target1,target2,method,category,type,race,gender,path,\n"
        + row.format("-", "real", "A", "RealVideo-RealAudio", "00028.mp4",
                     folder.format("RealVideo-RealAudio"))
        + row.format("id07686", "fsgan-wav2lip", "D", "FakeVideo-FakeAudio",
                     "00028_id07686_wavtolip.mp4", folder.format("FakeVideo-FakeAudio"))
        + row.format("id07686", "fsgan-wav2lip", "D", "FakeVideo-FakeAudio",
                     "00028_id07686_wavtolip.mp4", folder.format("FakeVideo-FakeAudio"))
    )
    df = fakeavceleb.build_manifest(tmp_path)
    validate_manifest(df, "fakeavceleb")
    df = df.set_index("rel_path")
    assert len(df) == 3  # the transcript is no item; the repeated row adds nothing
    assert tuple(df.loc[voice, ["label", "label_video", "label_audio"]]) == ("fake", "real", "fake")
    fake = df.loc[both]
    assert (fake["method"], fake["method_family"], fake["source_subject_id"]) == (
        "fsgan-wav2lip",
        "face_swap",
        "id07686",
    )
    assert (fake["g_ethnicity"], fake["g_gender"], fake["subject_id"]) == (
        "south_asian",
        "female",
        "id07689",
    )
    assert pd.isna(df.loc[real, "method"]) and pd.isna(df.loc[voice, "method"])  # no metadata row
    assert fakeavceleb.sample_stratum(both) == "FakeVideo-FakeAudio/Asian (South)"


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("Real/Proprietary/FEMALE/id001_F_ah.mp4", "real"),
        ("Real/Proprietary/MALE/miscellaneous/id200_M_ah.mp4", "real"),
        ("Real/Public/20-40/Male/PR_male_001.mp4", "real"),
        ("Fake/FaceSwap/Public/40-60/FEMALE/PR_female_002_converted.mp4", "fake"),
        ("Fake/DeepFaceLab/._id002_F_ah_id003_F_ah", None),
        ("Fake/Other/Proprietary/Female/id001_F_ah_id002_F_ah.mp4", None),
        ("Real/Public/Male/PR_male_001.mp4", None),  # Public needs its age folder
    ],
)
def test_indeepfake_labels(path, label):
    from deeptrace_bench.datasets import indeepfake

    assert indeepfake.label_from_path(path) == label


def test_indeepfake_labels_each_track_and_keeps_public_people_apart_by_age(tmp_path):
    from deeptrace_bench.datasets import indeepfake

    young = "Real/Public/20-40/Female/PR_female_001.mp4"
    old = "Real/Public/40-60/Female/PR_female_001.mp4"
    swap = "Fake/DeepFaceLab/Proprietary/Female/id001_F_ah_id002_F_ah.mp4"
    tts = "Fake/F5TTS+Wav2LIP/Public/20-40/female/PR_female_001_PR_female_003_1.mp4"
    _tree(tmp_path, [young, old, swap, tts, "Real/Proprietary/FEMALE/.DS_Store"])
    df = indeepfake.build_manifest(tmp_path)
    validate_manifest(df, "indeepfake")
    df = df.set_index("rel_path")
    assert len(df) == 4
    assert df.loc[young, "subject_id"] != df.loc[old, "subject_id"]  # numbering restarts per age
    assert (df.loc[young, "g_age"], df.loc[young, "g_gender"]) == ("20_40", "female")
    assert tuple(df.loc[swap, ["label_video", "method_family"]]) == ("fake", "face_swap")
    assert pd.isna(df.loc[swap, "label_audio"]) and pd.isna(df.loc[swap, "g_age"])
    assert tuple(df.loc[swap, ["subject_id", "source_subject_id"]]) == ("prop_id001", "prop_id002")
    assert tuple(df.loc[tts, ["method", "label_audio"]]) == ("f5tts_wav2lip", "fake")
    assert df.loc[tts, "source_subject_id"] == "public_20_40_PR_female_003"


INDIFACE = "drive/MyDrive/deepfakes_dataset_10sec"


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("Fold1/real/video5_1.mp4", "real"),
        ("Fold3/real/video24b_2.mp4", "real"),
        ("Fold1/real/gaussian_blurred_video5_1.mp4", None),  # altered copies of a real clip
        ("Fold1/real/sp_video5_1.mp4", None),
        ("Fold1/real/vb_video5_1.mp4", None),
        ("Fold1/fake/sim_out10_49_3.mp4", "fake"),
        ("Fold3/fake/results_ghost124b_24b_1.mp4", "fake"),
        ("Fold1/fake/video5_1.mp4", None),
        ("boxes/video5_1.mp4", None),
    ],
)
def test_indiface_labels(path, label):
    from deeptrace_bench.datasets import indiface

    assert indiface.label_from_path(f"{INDIFACE}/{path}") == label


def test_indiface_links_fakes_to_their_target_and_skips_empty_files(tmp_path):
    from deeptrace_bench.datasets import indiface

    real, fake = f"{INDIFACE}/Fold1/real/video49_3.mp4", f"{INDIFACE}/Fold1/fake/sim_out10_49_3.mp4"
    _tree(tmp_path, [real, fake, f"{INDIFACE}/Fold1/real/sp_video49_3.mp4"])
    (tmp_path / INDIFACE / "Fold1/real/video15_1.mp4").touch()
    df = indiface.build_manifest(tmp_path)
    validate_manifest(df, "indiface")
    df = df.set_index("rel_path")
    assert set(df.index) == {real, fake}
    assert df.loc[real, "subject_id"] == df.loc[fake, "subject_id"] == "49"
    assert tuple(df.loc[fake, ["method", "source_subject_id"]]) == ("simswap", "10")


def test_celeb_df_pp_keeps_only_listed_videos(tmp_path):
    from deeptrace_bench.datasets import celeb_df_pp

    real, swap = "Celeb-real/id0_0001.mp4", "Celeb-synthesis/FaceSwap/GHOST/id0_id1_0001.mp4"
    talk = "Celeb-synthesis/TalkingFace/FLOAT/id0_0001_test.mp4"
    _tree(tmp_path, [f"Celeb-DF-v3/{p}" for p in (real, swap, talk, "Celeb-real/id9_0009.mp4")])
    (tmp_path / celeb_df_pp.TEST_LIST).write_text(
        f"1 {real}\n0 {swap}\n0 {talk}\n0 missing/x/y.mp4\n"
    )
    df = celeb_df_pp.build_manifest(tmp_path)
    validate_manifest(df, "celeb_df_pp")
    assert dict(zip(df.rel_path, df.label, strict=True)) == {
        f"Celeb-DF-v3/{real}": "real",
        f"Celeb-DF-v3/{swap}": "fake",
        f"Celeb-DF-v3/{talk}": "fake",
    }
    assert list(df.method_family[1:]) == ["face_swap", "talking_head"]


def test_av_deepfake1m_labels_each_track(tmp_path):
    import json

    from deeptrace_bench.datasets import av_deepfake1m

    kinds = {
        "real": "real",
        "fake_video_real_audio": "visual_modified",
        "real_video_fake_audio": "audio_modified",
        "fake_video_fake_audio": "both_modified",
    }
    _tree(tmp_path, [f"val/id1/v/1/{name}.mp4" for name in kinds])
    entries = [{"file": f"id1/v/1/{n}.mp4", "modify_type": k} for n, k in kinds.items()]
    entries.append({"file": "id1/v/2/real.mp4", "modify_type": "real"})  # not on disk
    (tmp_path / av_deepfake1m.METADATA).write_text(json.dumps(entries))
    df = av_deepfake1m.build_manifest(tmp_path)
    validate_manifest(df, "av_deepfake1m")
    assert list(zip(df.label, df.label_video, df.label_audio, strict=True)) == [
        ("real", "real", "real"),
        ("fake", "fake", "real"),
        ("fake", "real", "fake"),
        ("fake", "fake", "fake"),
    ]


def test_deepfake_eval_audio_uses_all_splits_and_only_present_files(tmp_path):
    meta = (
        "Filename,Ground Truth,Finetuning Set\n"
        "one.mp3,Real,Train\ntwo.dat,Fake,Test\nthree.mp4,Fake,\n"
    )
    (tmp_path / deepfake_eval_2024.META).write_text(meta)
    labels = deepfake_eval_2024.labels_from_metadata({deepfake_eval_2024.META: meta.encode()})
    assert labels == {
        "audio-data/one.mp3": "real",
        "audio-data/two.dat": "fake",
        "audio-data/three.mp4": "fake",
    }
    _tree(tmp_path, ["audio-data/one.mp3", "audio-data/three.mp4", "video-data/extra.mp4"])
    df = deepfake_eval_2024.build_manifest(tmp_path)
    validate_manifest(df, "deepfake_eval_2024")
    assert df["modality"].tolist() == ["audio", "audio"]
    assert dict(zip(df.rel_path, df.label, strict=True)) == {
        "audio-data/one.mp3": "real",
        "audio-data/three.mp4": "fake",
    }


@pytest.mark.parametrize("name", ["one.mp3", "../other.mp3"])
def test_deepfake_eval_rejects_duplicate_or_invalid_names(name):
    meta = f"Filename,Ground Truth\none.mp3,Real\n{name},Fake\n"
    with pytest.raises(ValueError, match="filename"):
        deepfake_eval_2024.labels_from_metadata({deepfake_eval_2024.META: meta.encode()})

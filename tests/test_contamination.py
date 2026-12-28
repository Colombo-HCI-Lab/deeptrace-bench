"""The contamination guard on the real configs and on hand-made cases."""

from __future__ import annotations

import pytest

from deeptrace_bench.eval.contamination import Verdict, check
from deeptrace_bench.registry import Component, EvalsetConfig, ModelConfig, TrainingData


def _evalset(*datasets: str, split: str | None = None) -> EvalsetConfig:
    comps = [Component(dataset=d, filter={"split": split} if split else {}) for d in datasets]
    return EvalsetConfig(
        id="t",
        modality="audio",
        role="south_asian",
        pairing="same_corpus",
        components=comps,
        status="pending_access",
    )


def test_havic_is_refused_on_fakeavceleb(registry):
    result = check(registry.model("havic"), registry.evalset("fakeavceleb"), registry)
    assert result.verdict == Verdict.CONTAMINATED


def test_havic_is_clean_on_dfplatter(registry):
    result = check(registry.model("havic"), registry.evalset("dfplatter_sample"), registry)
    assert result.verdict == Verdict.CLEAN


def test_training_on_an_included_dataset_is_refused(registry):
    # Celeb-DF++'s real videos are Celeb-DF v2's, and GenConViT trained on a random split of those
    result = check(registry.model("genconvit"), registry.evalset("celeb_df_pp_test"), registry)
    assert result.verdict == Verdict.CONTAMINATED
    clean = check(registry.model("xception"), registry.evalset("celeb_df_pp_test"), registry)
    assert clean.verdict == Verdict.CLEAN


def test_aasist3_is_refused_on_mlaad(registry):
    result = check(registry.model("aasist3"), registry.evalset("mlaad_hi"), registry)
    assert result.verdict == Verdict.CONTAMINATED


def test_reproduction_on_the_test_split_is_clean(registry):
    assert (
        check(registry.model("xception"), registry.evalset("ffpp_test"), registry).verdict
        == Verdict.CLEAN
    )
    assert (
        check(registry.model("aasist"), registry.evalset("asvspoof2019_la_eval"), registry).verdict
        == Verdict.CLEAN
    )


def test_wave_one_is_clean_on_the_open_south_asian_sets(registry):
    for model_id in ("aasist", "aasist_l", "xlsr_aasist"):
        for evalset_id in ("urdu_csalt", "banglafake", "indicsynth_hi", "mlaad_si"):
            verdict = check(
                registry.model(model_id), registry.evalset(evalset_id), registry
            ).verdict
            # BanglaFake's mozilla sub-corpus is Common Voice, which XLS-R was pretrained on.
            expected = (
                Verdict.SOURCE_OVERLAP
                if (model_id, evalset_id) == ("xlsr_aasist", "banglafake")
                else Verdict.CLEAN
            )
            assert verdict == expected, (model_id, evalset_id)


def test_training_on_the_whole_dataset_without_a_list_is_contaminated(registry):
    model = ModelConfig(
        id="m",
        name="m",
        modality="audio",
        status="test",
        licence="-",
        training_data=[TrainingData(dataset="urdu_csalt", level="train")],
    )
    assert check(model, _evalset("urdu_csalt"), registry).verdict == Verdict.CONTAMINATED


def test_an_items_list_turns_refusal_into_exclusion(registry):
    model = ModelConfig(
        id="m",
        name="m",
        modality="audio",
        status="test",
        licence="-",
        training_data=[
            TrainingData(dataset="urdu_csalt", level="finetune", items_file="splits/x.txt")
        ],
    )
    result = check(model, _evalset("urdu_csalt"), registry)
    assert result.verdict == Verdict.OVERLAP_EXCLUDED
    assert result.exclude_items_files == ["splits/x.txt"]


def test_shared_source_corpus_is_a_warning(registry):
    # FakeAVCeleb is derived from VoxCeleb2, so training on VoxCeleb2 overlaps its identities.
    model = ModelConfig(
        id="m",
        name="m",
        modality="video",
        status="test",
        licence="-",
        training_data=[TrainingData(dataset="voxceleb2", level="train")],
    )
    assert check(model, registry.evalset("fakeavceleb"), registry).verdict == Verdict.SOURCE_OVERLAP


def test_pretraining_on_the_evalset_dataset_is_a_warning(registry):
    model = ModelConfig(
        id="m",
        name="m",
        modality="audio",
        status="test",
        licence="-",
        training_data=[TrainingData(dataset="indicsuperb", level="pretrain")],
    )
    assert (
        check(model, registry.evalset("indicsynth_hi"), registry).verdict == Verdict.SOURCE_OVERLAP
    )


def test_sets_that_both_draw_on_youtube_do_not_overlap(registry):
    # "From YouTube" names no particular videos, so FF++ training data says nothing about
    # DF-Platter's real videos; only a shared, identifiable corpus counts as overlap.
    verdict = check(registry.model("xception"), registry.evalset("dfplatter_sample"), registry)
    assert verdict.verdict == Verdict.CLEAN, verdict.reasons


@pytest.mark.parametrize("model_id", ["df_arena_500m", "df_arena_1b"])
def test_df_arena_is_refused_where_it_trained_and_clean_elsewhere(registry, model_id):
    model = registry.model(model_id)
    for evalset_id, expected in [
        ("asvspoof2019_la_eval", Verdict.CONTAMINATED),
        ("mlaad_si", Verdict.CONTAMINATED),
        ("in_the_wild", Verdict.CLEAN),
        ("urdu_csalt", Verdict.CLEAN),
        ("banglafake", Verdict.SOURCE_OVERLAP),
    ]:
        verdict = check(model, registry.evalset(evalset_id), registry).verdict
        assert verdict == expected, (model_id, evalset_id, verdict)


def test_youtube_sourced_mavos_is_clean_for_ffpp_models(registry):
    verdict = check(registry.model("xception"), registry.evalset("mavos_dd_hi_video"), registry)
    assert verdict.verdict == Verdict.CLEAN, verdict.reasons


@pytest.mark.parametrize("model_id", ["tall_mavos", "avff_mavos", "mrdf_mavos"])
def test_mavos_baselines_may_run_on_the_languages_held_out_of_their_training(registry, model_id):
    """Hindi and German are test only in MAVOS-DD, but its generators were in training."""
    model = registry.model(model_id)
    evalsets = ["mavos_dd_hi_video", "mavos_dd_de_video_quick"]
    for evalset_id in evalsets:
        verdict = check(model, registry.evalset(evalset_id), registry).verdict
        assert verdict == Verdict.SOURCE_OVERLAP, evalset_id


def test_mrdf_is_refused_on_fakeavceleb(registry):
    result = check(registry.model("mrdf_mavos"), registry.evalset("fakeavceleb"), registry)
    assert result.verdict == Verdict.CONTAMINATED


@pytest.mark.parametrize("evalset", ["hidf_video", "hidf_video_quick"])
def test_hidf_includes_fakeavceleb_interviews(registry, evalset):
    for model in ["havic", "mrdf_mavos"]:
        assert (
            check(registry.model(model), registry.evalset(evalset), registry).verdict
            == Verdict.CONTAMINATED
        )
    assert (
        check(registry.model("avh_align"), registry.evalset(evalset), registry).verdict
        == Verdict.SOURCE_OVERLAP
    )
    assert (
        check(registry.model("ftcn"), registry.evalset(evalset), registry).verdict == Verdict.CLEAN
    )

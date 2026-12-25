"""NPR and Forensics Adapter load strictly and score each crop (the scoring tests need their
weights); Forensics Adapter's scores repeat although upstream's own don't."""

from __future__ import annotations

import numpy as np
import pytest

from deeptrace_bench.models.base import load_detector, without_copies
from deeptrace_bench.models.forensics_adapter import _SHARED

from .test_df_arena import _ready


def test_only_true_copies_of_clip_are_dropped():
    import torch

    proj = torch.arange(4.0)
    state = {"clip_model.visual.proj": proj, "rec_attn_clip.proj": proj.clone(), "adapter.x": proj}
    assert set(without_copies(state, _SHARED, "x")) == {"clip_model.visual.proj", "adapter.x"}
    state["rec_attn_clip.proj"] = proj + 1
    with pytest.raises(ValueError, match="rec_attn_clip.proj"):
        without_copies(state, _SHARED, "x")


@pytest.mark.parametrize("model_id", ["npr", "forensics_adapter"])
def test_scores_repeat_and_do_not_depend_on_the_batch(registry, model_id):
    if not _ready(registry, model_id):
        pytest.skip(f"run scripts/setup_models.py {model_id} first")
    detector = load_detector(registry.model(model_id))
    detector.load("cpu")
    crops = np.random.default_rng(0).integers(0, 255, (3, 256, 256, 3), dtype=np.uint8)
    scores = detector.score(crops)
    assert scores.shape == (3,) and ((scores >= 0) & (scores <= 1)).all()
    np.testing.assert_allclose(detector.score(crops), scores, atol=1e-6)
    np.testing.assert_allclose(detector.score(crops[:1]), scores[:1], atol=1e-4)

"""Score one model on one evalset, resumably.

Examples:
    uv run scripts/score.py --model aasist --evalset asvspoof2019_la_eval
    uv run scripts/score.py --model aasist --evalset urdu_csalt --shard 3/8 --device cuda
    uv run scripts/score.py --smoke --model gend --evalset unidatapro_videos --save-crops 4

Refuses a model that can't read the evalset's modality (exit 2), then checks contamination
(a contaminated pair is refused unless ``--force``), creates or resumes the run
(``scores/<run_id>/run.json`` in the store), and scores every item not yet scored. Video and
image items go through the shared face pipeline (``preprocess/faces.py``); audio models get
each item's audio (an audio-video item's audio track) cut into windows. ``--shard i/n``
scores one stable slice, for SLURM array jobs.
``--save-crops K`` keeps up to K face crops per item under the run's ``crops/`` folder, for
people to look at. ``--smoke`` works in the smoke namespace (``DTB_ROOT/smoke/``).
``--rescore-untimed`` moves aside score parts from before per-item timing existed and scores
those items again, so the run's compute numbers cover it all. Each invocation records what it
cost (phases, GPU load, memory, energy, the machine) in the run's ``telemetry/`` folder; see
``deeptrace_bench.telemetry``.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys

from deeptrace_bench import evalset as evalsets
from deeptrace_bench.eval.contamination import Verdict, check
from deeptrace_bench.fetch import locked_hashes
from deeptrace_bench.models.base import load_detector, resolve_device, set_tf32
from deeptrace_bench.paths import namespace, prepare_store, use_namespace
from deeptrace_bench.registry import Modality, Registry, accepts
from deeptrace_bench.runs import config_hash, start_run
from deeptrace_bench.score import (
    WHOLE_FRAME_INPUTS,
    build_loader,
    part_prefix,
    score_items,
    shard_items,
    supersede_untimed,
)
from deeptrace_bench.telemetry import Session

log = logging.getLogger("score")


def main() -> int:
    """Parse arguments and run scoring."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--evalset", required=True)
    parser.add_argument("--shard", default="0/1", help="i/n: score shard i of n")
    parser.add_argument("--device", default="auto", help="auto (cuda, mps, cpu), or a device")
    parser.add_argument("--preprocessing", choices=["shared", "native"], default="shared")
    parser.add_argument("--force", action="store_true", help="score even if contaminated")
    parser.add_argument("--save-crops", type=int, default=0, metavar="K", help="keep K crops")
    parser.add_argument("--smoke", action="store_true", help="use the smoke namespace")
    parser.add_argument(
        "--rescore-untimed", action="store_true", help="score again items scored before timing"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # A job cut off at its time limit gets SIGTERM; exiting through SystemExit lets the session
    # write its telemetry, so the items it scored keep counting as measured.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if args.smoke:
        use_namespace("smoke")

    registry = Registry.load()
    model = registry.model(args.model)
    evalset = registry.evalset(args.evalset)

    # Everything that can refuse the pair runs before a run folder is created.
    if not accepts(model, evalset):
        log.error(
            "%s (%s) can't score %s (%s)", model.id, model.modality, evalset.id, evalset.modality
        )
        return 2
    # An audio model on an audio-video evalset hears the audio track; a video model sees the
    # frames. So the model, not the evalset, decides which loader runs.
    is_audio = model.modality == Modality.AUDIO
    if args.preprocessing == "native" and not is_audio:
        log.error("native preprocessing for video and image models isn't built yet")
        return 2

    verdict = check(model, evalset, registry)
    for reason in verdict.reasons:
        log.info("contamination: %s", reason)
    if verdict.verdict == Verdict.CONTAMINATED and not args.force:
        log.error(
            "%s on %s is contaminated; refusing (use --force to override)", model.id, evalset.id
        )
        return 2

    items = evalsets.load_items(evalset)
    if verdict.exclude_items_files:
        total = len(items)
        items = evalsets.drop_seen(items, verdict.exclude_items_files)
        log.info("left out %d of %d items the model saw in training", total - len(items), total)
    index, count = (int(x) for x in args.shard.split("/"))
    items = shard_items(items, index, count)
    prefix = part_prefix(index, count)

    # The face detector's weights are part of what defines a video or image run that uses it.
    weights = dict(locked_hashes(model.id))
    if not is_audio and model.input.get("inputs") not in WHOLE_FRAME_INPUTS:
        tool = registry.face_detector()
        weights.update({f"{tool.id}/{k}": v for k, v in locked_hashes(tool.id).items()})

    prepare_store()
    device = resolve_device(args.device)
    set_tf32(registry.eval.compute["tf32"])
    record, directory = start_run(
        model_id=model.id,
        evalset_id=evalset.id,
        upstream_commit=model.upstream.commit if model.upstream else None,
        weights_sha256=weights,
        config_hashes={
            "model": config_hash(model),
            "evalset": config_hash(evalset),
            "eval": config_hash(registry.eval),
        },
        preprocessing=args.preprocessing,
        session={"device": device, "namespace": namespace(), "shard": args.shard},
    )
    log.info("run %s, shard %d/%d, %d items", record.run_id, index, count, len(items))
    if args.rescore_untimed:
        supersede_untimed(directory)

    with Session(directory, device, prefix) as session:
        loader, aggregate = build_loader(
            registry,
            model,
            device,
            crops_dir=directory / "crops" if args.save_crops else None,
            save_crops=args.save_crops,
            prefix=prefix,
        )
        session.mark("build_loader")
        detector = load_detector(model)
        detector.load(device)
        session.mark("load_model")
        try:
            n = score_items(detector, items, loader, directory, aggregate=aggregate, prefix=prefix)
            session.items = n
        finally:
            if hasattr(loader, "close"):
                loader.close()
            session.mark("score")
    log.info("scored %d items into %s", n, directory)
    return 0


if __name__ == "__main__":
    sys.exit(main())

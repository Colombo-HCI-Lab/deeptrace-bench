"""Fill a pair from scores the same model already gave the same clips under another evalset.

Examples:
    uv run scripts/reuse_scores.py --model gend --evalset indeepfake_av_quick --from indeepfake
    uv run scripts/evaluate.py --model gend --evalset indeepfake_av_quick --publish

Some evalsets hold the same clips and differ only in which track decides the label, or are a
subset of a full set. A model's score for a clip doesn't depend on the label, so scoring those
clips again would only repeat it. This copies the rows into a new run, whose record names the
run they came from (``scores_from``); ``evaluate.py`` then applies the target's own labels.

Refuses (exit 2) a contaminated pair, a source scored under other configs, a target that already
has scores, and a target with any clip the source never scored.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import asdict

from deeptrace_bench import evalset as evalsets
from deeptrace_bench.eval.contamination import Verdict, check
from deeptrace_bench.paths import namespace, prepare_store, run_dir, scores_root
from deeptrace_bench.registry import Registry, accepts
from deeptrace_bench.runs import config_hash, load_record, start_run
from deeptrace_bench.score import part_prefix, read_scores
from deeptrace_bench.status import is_current

log = logging.getLogger("reuse_scores")


def reuse(registry: Registry, model_id: str, evalset_id: str, source_id: str) -> str:
    """Create the target run from the source's scores and return its id.

    Raises:
        ValueError: when the source can't stand in for scoring the target.
    """
    model, evalset = registry.model(model_id), registry.evalset(evalset_id)
    if not accepts(model, evalset):
        raise ValueError(f"{model_id} can't read {evalset_id}")
    verdict = check(model, evalset, registry)
    if verdict.verdict == Verdict.CONTAMINATED:
        raise ValueError(f"{model_id} on {evalset_id} is contaminated")

    eval_hash = config_hash(registry.eval)
    records = [load_record(p) for p in scores_root().glob(f"{model_id}__{source_id}__*/run.json")]
    records = [
        r
        for r in records
        if r.config_hashes["eval"] == eval_hash
        and is_current(asdict(r), model, registry.evalset(source_id))
    ]
    if len(records) != 1:
        raise ValueError(f"{len(records)} current runs of {model_id} on {source_id}, need one")
    source = records[0]

    items = evalsets.load_items(evalset)
    if verdict.exclude_items_files:
        items = evalsets.drop_seen(items, verdict.exclude_items_files)
    scores = read_scores(run_dir(source.run_id))
    if scores["item_id"].duplicated().any():
        raise ValueError(f"{source.run_id} scored some clips twice")
    rows = scores[scores["item_id"].isin(items["item_id"])]
    if len(rows) != len(items):
        raise ValueError(f"{source.run_id} lacks {len(items) - len(rows)} of {len(items)} clips")

    prepare_store()
    record, directory = start_run(
        model_id=model_id,
        evalset_id=evalset_id,
        upstream_commit=source.upstream_commit,
        weights_sha256=source.weights_sha256,
        config_hashes={
            "model": config_hash(model),
            "evalset": config_hash(evalset),
            "eval": eval_hash,
        },
        preprocessing=source.preprocessing,
        session={"namespace": namespace(), "scores_from": source.run_id},
    )
    if any(directory.glob("part-*.parquet")):
        raise ValueError(f"{record.run_id} already has scores")
    path = directory / f"{part_prefix(0, 1)}-00000.parquet"
    tmp = path.with_name(path.name + ".tmp")
    rows.to_parquet(tmp, index=False)
    tmp.rename(path)
    log.info("%s: %d scores from %s", record.run_id, len(rows), source.run_id)
    return record.run_id


def main() -> int:
    """Parse arguments and fill one pair."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--evalset", required=True)
    parser.add_argument("--from", dest="source", required=True, help="the evalset already scored")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        reuse(Registry.load(), args.model, args.evalset, args.source)
    except ValueError as exc:
        log.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

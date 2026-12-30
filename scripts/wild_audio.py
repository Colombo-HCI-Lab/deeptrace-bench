"""Controlled partial-spoof tests and diagnostics for the two web audio collections.

Use --archive for the private benchmark archive. Only aggregate tables go into results.
The private window scores and acoustic measurements come from wild_windows.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from deeptrace_bench.manifest import content_hash
from deeptrace_bench.paths import PUBLISHED_RESULTS_DIR, manifest_path, store_root
from deeptrace_bench.score import read_scores

OLD = "in_the_wild"
NEW = "deepfake_eval_2024_audio"
LEAD = "df_arena_1b"
DATASETS = {OLD: OLD, NEW: "deepfake_eval_2024"}


def manifest(ev: str) -> pd.DataFrame:
    """Require the same labels and files as the published evaluation."""
    dataset = DATASETS[ev]
    frame = pd.read_parquet(manifest_path(dataset))
    ref = PUBLISHED_RESULTS_DIR / "manifests" / f"{dataset}.json"
    if (
        frame.item_id.duplicated().any()
        or content_hash(frame) != json.loads(ref.read_text())["content_hash"]
    ):
        raise ValueError("manifest differs from published run")
    return frame.set_index("item_id").sort_index()


def align(items: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Refuse partial, duplicate, mislabelled or unexpected scores."""
    scores = scores.set_index("item_id").sort_index()
    if not items.index.equals(scores.index):
        raise ValueError("item mismatch")
    if "label" in scores and not scores.label.equals(items.label):
        raise ValueError("label mismatch")
    return items.join(scores.drop(columns="label", errors="ignore"), validate="1:1")


def positives(real: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Flag above the first excluded real score, keeping ties below the 5% cap."""
    if not len(real) or not np.isfinite(real).all() or not np.isfinite(scores).all():
        raise ValueError("need finite scores and genuine controls")
    return scores > np.sort(real)[-1 - len(real) // 20]


def pool(sequence: np.ndarray) -> dict[str, np.ndarray]:
    """Score one or many clips by the mean, maximum or mean of up to two peaks."""
    if sequence.shape[-1] == 0 or not np.isfinite(sequence).all():
        raise ValueError("missing window scores")
    return {
        "mean": sequence.mean(axis=-1),
        "max": sequence.max(axis=-1),
        "top2": np.sort(sequence, axis=-1)[..., -2:].mean(axis=-1),
    }


def mixtures(items: pd.DataFrame, seed: int, size: int = 8) -> tuple[np.ndarray, np.ndarray, int]:
    """Pair disjoint sets of single-window real and fake scores within each speaker."""
    rng = np.random.default_rng(seed)
    pairs = []
    for _, group in items.loc[items.n_windows == 1].sort_index().groupby("subject_id"):
        real, fake = (
            group.loc[group.label == label, "score"].to_numpy() for label in ("real", "fake")
        )
        n = min(len(real), len(fake)) // size * size
        if n:
            pairs.append(
                np.stack([rng.permutation(x)[:n].reshape(-1, size) for x in (real, fake)], axis=1)
            )
    if not pairs:
        raise ValueError("no matched speakers")
    joined = np.concatenate(pairs)
    return joined[:, 0], joined[:, 1], len(pairs)


def dilution(items: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Replace 1, 2, 4 or 8 of eight windows. The same real sequences set all cutoffs."""
    real, fake, speakers = mixtures(items, seed)
    controls = pool(real)
    rows = []
    for k in [1, 2, 4, 8]:
        scores = pool(np.column_stack([fake[:, :k], real[:, k:]]))
        for method, values in scores.items():
            ref = controls[method]
            rows.append(
                dict(
                    seed=seed,
                    speakers=speakers,
                    sequences=len(real),
                    fake_windows=k,
                    pooling=method,
                    fp=positives(ref, ref).sum(),
                    tp=positives(ref, values).sum(),
                    tpr=positives(ref, values).mean(),
                )
            )
    return pd.DataFrame(rows)


def published(model: str, ev: str) -> tuple[Path, dict]:
    """Find the unique clean run for this detector and release."""
    (path,) = PUBLISHED_RESULTS_DIR.glob(f"{model}__{ev}__*")
    summary = json.loads((path / "summary.json").read_text())
    parity = json.loads((PUBLISHED_RESULTS_DIR / "parity" / f"{model}.json").read_text())
    if summary["verdict"] != "clean" or not parity["passed"]:
        raise ValueError("unverified model")
    return path, summary["overall"]


def shared(archive: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recompute detection and compare errors at fixed budgets and fixed thresholds."""
    items = manifest(NEW)
    real = items.label.eq("real").to_numpy()
    hits = {}
    rows = []
    for path in sorted(PUBLISHED_RESULTS_DIR.glob(f"*__{NEW}__*")):
        model = path.name.split("__")[0]
        older, before = published(model, OLD)
        _, after = published(model, NEW)
        a, b = [json.loads((x / "provenance.json").read_text()) for x in (older, path)]
        if a["config_hashes"]["eval"] != b["config_hashes"]["eval"] or any(
            a[key] != b[key] for key in ("weights_sha256", "upstream_commit")
        ):
            raise ValueError("incompatible runs")
        scored = align(items, pd.read_parquet(archive / "runs" / path.name / "items.parquet"))
        x = scored.score.to_numpy()
        pred = positives(x[real], x)
        if (
            not scored.status.eq("ok").all()
            or abs(pred[~real].mean() - after["tpr_at_fpr05"]) > 1e-10
            or abs(roc_auc_score(~real, x) - after["auc"]) > 1e-10
        ):
            raise ValueError("failed to reproduce published metrics")
        hits[model] = pred
        transfer = x >= before["threshold"]
        rows.append(
            dict(
                model=model,
                old_auc=before["auc"],
                new_auc=after["auc"],
                old_tpr05=before["tpr_at_fpr05"],
                new_tpr05=after["tpr_at_fpr05"],
                old_fpr_eer=before["fpr"],
                old_tpr_eer=1 - before["fnr"],
                transfer_fpr=transfer[real].mean(),
                transfer_tpr=transfer[~real].mean(),
            )
        )
    if len(hits) != 11:
        raise ValueError("expected all eleven detectors")
    items["votes"] = pd.DataFrame(hits).sum(axis=1).to_numpy()
    items["lead"] = hits[LEAD]
    return items, pd.DataFrame(rows)


def metadata(items: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """Read file sizes and public annotations in memory without downloading recordings."""
    import io

    import requests
    from huggingface_hub import HfApi, get_token, hf_hub_url

    from deeptrace_bench.registry import Registry
    from deeptrace_bench.remote_zip import open_remote_zip

    reg = Registry.load()
    access = reg.dataset(DATASETS[NEW]).access
    tree = HfApi().list_repo_tree(
        access.repo, path_in_repo="audio-data", repo_type="dataset", revision=access.revision
    )
    sizes = {x.path: x.size for x in tree}
    with open_remote_zip(next(iter(reg.dataset(OLD).access.urls.values()))) as z:
        older = {x.filename: x.file_size for x in z.infolist()}
    url = hf_hub_url(
        access.repo, "audio-metadata-publish.csv", repo_type="dataset", revision=access.revision
    )
    response = requests.get(url, headers={"Authorization": "Bearer " + get_token()}, timeout=60)
    response.raise_for_status()
    notes = pd.read_csv(io.BytesIO(response.content), keep_default_na=False)
    notes.index = "deepfake_eval_2024/" + notes.Filename
    if not notes["Ground Truth"].str.lower().sort_index().equals(items.label):
        raise ValueError("metadata labels have changed")
    text = notes["Public Comments"]
    items["comment"] = text.str.strip().ne("")
    items["lip_sync"] = text.str.contains(r"(?i)\blip[ -]?sync")
    items["audio_term"] = text.str.contains(r"(?i)\b(?:audio|voice|speech|dubbed)\b")
    items["test"] = notes["Finetuning Set"].eq("Test")
    rows = []
    for ev, frame, files in [(OLD, old, older), (NEW, items, sizes)]:
        # ceil(duration / window) fixes an interval for the container data rate.
        # The one-window cases have already passed the one-second minimum.
        b = frame.rel_path.map(files) * 8 / 1000
        if b.isna().any():
            raise ValueError("missing release sizes")
        frame["low"] = b / (frame.n_windows * (64600 / 16000))
        frame["high"] = b / ((frame.n_windows - 1) * (64600 / 16000)).clip(lower=1)
        groups = {"real": frame.label == "real", "fake": frame.label == "fake"}
        if ev == NEW:
            groups.update(
                missed=groups["fake"] & frame.votes.eq(0), caught=groups["fake"] & frame.votes.gt(0)
            )
        for group, mask in groups.items():
            g = frame[mask]
            row = dict(
                evalset=ev,
                group=group,
                clips=len(g),
                median_windows=g.n_windows.median(),
                median_kbps_lower=g.low.median(),
                median_kbps_upper=g.high.median(),
            )
            if ev == NEW:
                row.update(
                    mp3_suffix=g.rel_path.str.lower().str.endswith(".mp3").sum(),
                    **{k: g[k].sum() for k in ["comment", "lip_sync", "audio_term", "test"]},
                )
            rows.append(row)
    return pd.DataFrame(rows)


def by_length(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Equalize the window-count distribution within each class on common support."""
    from sklearn.metrics import roc_curve

    rows = []
    for ev, frame in [(OLD, old), (NEW, new)]:
        for name, subset in [
            ("all", frame),
            ("matched_2_to_6", frame[frame.n_windows.between(2, 6)]),
        ]:
            fake = subset.label == "fake"
            weights = np.ones(len(subset))
            if name != "all":
                cells = subset.groupby(["label", "n_windows"])
                if len(cells) != 10:
                    raise ValueError("empty matching cell")
                weights = 1 / cells.score.transform("size")
            fp, tp, _ = roc_curve(fake, subset.score, sample_weight=weights)
            rows.append(
                dict(
                    evalset=ev,
                    sample=name,
                    real=(~fake).sum(),
                    fake=fake.sum(),
                    tpr05=tp[fp <= 0.05].max(),
                    auc=roc_auc_score(fake, subset.score, sample_weight=weights),
                )
            )
    return pd.DataFrame(rows)


def paired_changes(scores: pd.DataFrame, real: np.ndarray) -> dict:
    """Paired clip bootstrap, stratified by label. Refit each threshold in every draw."""
    rng = np.random.default_rng(20261230)
    genuine, fake = scores.to_numpy()[real], scores.to_numpy()[~real]
    changes = []
    for _ in range(2000):
        r = genuine[rng.integers(len(genuine), size=len(genuine))]
        f = fake[rng.integers(len(fake), size=len(fake))]
        k = len(r) - len(r) // 20 - 1
        rates = (f > np.partition(r, k, axis=0)[k]).mean(axis=0)
        changes.append(rates - rates[scores.columns.get_loc("mean")])
    return dict(zip(scores.columns, np.quantile(changes, [0.025, 0.975], axis=0).T, strict=True))


def from_windows(ev: str, model: str) -> pd.DataFrame:
    """Rebuild per-clip metrics with different pooling on the very same windows."""
    parts = store_root() / "quality" / "wild_audio" / ev / model
    frame = align(manifest(ev), read_scores(parts))
    path, ref = published(model, ev)
    published_windows = json.loads((path / "summary.json").read_text())["compute"]["windows"]
    if (
        frame.status.eq("too_short").sum() != ref["n_failed"]
        or not frame.status.isin(["ok", "too_short"]).all()
    ):
        raise ValueError("window exclusions changed")
    ok = frame[frame.status == "ok"]
    if ok.windows.map(len).sum() != published_windows:
        raise ValueError("wrong number of windows")
    scores = pd.DataFrame([pool(x) for x in ok.windows])
    real = ok.label.eq("real").to_numpy()
    rows = []
    intervals = paired_changes(scores, real) if ev == NEW and model == LEAD else {}
    mean_hits = None
    for method in scores:
        x = scores[method].to_numpy()
        decisions = positives(x[real], x)
        if method == "mean":
            if (
                abs(roc_auc_score(~real, x) - ref["auc"]) > 0.001
                or abs(decisions[~real].mean() - ref["tpr_at_fpr05"]) > 0.001
            ):
                raise ValueError("baseline changed")
            mean_hits = decisions
        rows.append(
            dict(
                evalset=ev,
                model=model,
                pooling=method,
                real=real.sum(),
                fake=(~real).sum(),
                fp=decisions[real].sum(),
                tp=decisions[~real].sum(),
                real_at_one=(x[real] == 1).sum(),
                fake_at_one=(x[~real] == 1).sum(),
                change_lo=intervals.get(method, (None, None))[0],
                change_hi=intervals.get(method, (None, None))[1],
                gained=(~real & decisions & ~mean_hits).sum(),
                lost=(~real & ~decisions & mean_hits).sum(),
                auc=roc_auc_score(~real, x),
                tpr05=decisions[~real].mean(),
            )
        )
    return pd.DataFrame(rows)


def duration_checks(items: pd.DataFrame) -> pd.DataFrame:
    """Compare one overall threshold with thresholds specific to each length range."""
    parts = store_root() / "quality" / "wild_audio" / NEW / LEAD
    frame = align(items, read_scores(parts).drop(columns="status"))
    if not frame.windows.map(len).equals(frame.n_windows.astype("int64")):
        raise ValueError("window counts disagree")
    scores = pd.DataFrame([pool(x) for x in frame.windows])
    real = frame.label.eq("real").to_numpy()
    shared_miss = (~real) & frame.votes.eq(0).to_numpy()
    bands = pd.cut(frame.n_windows, [0, 6, 30, np.inf], labels=["1-6", "7-30", "31+"])
    rows = []
    for method in scores:
        x = scores[method].to_numpy()
        global_hits = positives(x[real], x)
        if method == "mean" and not np.array_equal(global_hits, frame.lead):
            raise ValueError("mean decisions changed")
        for name in bands.cat.categories:
            mask = bands.eq(name).to_numpy()
            for kind, hits in [
                ("overall", global_hits),
                ("within_band", positives(x[real & mask], x)),
            ]:
                rows.append(
                    dict(
                        pooling=method,
                        windows=name,
                        cutoff=kind,
                        real=(real & mask).sum(),
                        fake=(~real & mask).sum(),
                        fp=(real & mask & hits).sum(),
                        tp=(~real & mask & hits).sum(),
                        shared_misses=(mask & shared_miss).sum(),
                        recovered=(mask & shared_miss & hits).sum(),
                    )
                )
    return pd.DataFrame(rows)


def matched_conditions(frame: pd.DataFrame) -> pd.DataFrame:
    """Match shared misses to detected fakes by codec, window count and nearest duration."""
    from scipy.optimize import linear_sum_assignment

    fake = frame.loc[frame.label == "fake"].sort_index()
    rng = np.random.default_rng(20261230)
    rows = []
    for measure in ["speech", "quiet", "background_db", "rolloff_hz", "stream_kbps"]:
        pairs = []
        for _, group in fake.dropna(subset=[measure]).groupby(["codec", "n_windows"]):
            left, right = group[group.votes == 0], group[group.votes > 0]
            if left.empty or right.empty:
                continue
            distance = np.abs(left.seconds.to_numpy()[:, None] - right.seconds.to_numpy())
            i, j = linear_sum_assignment(distance)
            pairs.extend(
                zip(
                    left[measure].to_numpy()[i],
                    right[measure].to_numpy()[j],
                    distance[i, j],
                    strict=True,
                )
            )
        a, b, gap = np.array(pairs).T
        delta = a - b
        # Five exploratory comparisons, Bonferroni-adjusted paired bootstrap.
        boot = rng.choice(delta, (10000, len(delta))).mean(axis=1)
        lo, hi = np.quantile(boot, [0.005, 0.995])
        rows.append(
            dict(
                measure=measure,
                pairs=len(delta),
                mean_gap_seconds=gap.mean(),
                missed=a.mean(),
                caught=b.mean(),
                difference=delta.mean(),
                lower=lo,
                upper=hi,
            )
        )
    return pd.DataFrame(rows)


def acoustic_summary(items: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """Compare per-clip measures separately for each label and shared miss group."""
    rows = []
    codecs = []
    for ev, clips in [(OLD, old), (NEW, items)]:
        parts = store_root() / "quality" / "wild_audio" / ev / "conditions"
        measured = align(manifest(ev), read_scores(parts))
        frame = clips.join(measured.drop(columns=manifest(ev).columns), validate="1:1")
        groups = {"real": frame.label == "real", "fake": frame.label == "fake"}
        if ev == NEW:
            groups.update(
                missed=groups["fake"] & frame.votes.eq(0), caught=groups["fake"] & frame.votes.gt(0)
            )
            matched_conditions(frame).to_csv(
                PUBLISHED_RESULTS_DIR / "audio_matched.csv", index=False
            )
        for group, mask in groups.items():
            g = frame[mask]
            for codec, count in g.codec.value_counts().items():
                codecs.append(dict(evalset=ev, group=group, codec=codec, count=count))
            for field in [
                "seconds",
                "speech",
                "quiet",
                "background_db",
                "rolloff_hz",
                "stream_kbps",
                "source_hz",
            ]:
                x = g[field].dropna()
                rows.append(
                    dict(
                        evalset=ev,
                        group=group,
                        measure=field,
                        n=len(x),
                        total=len(g),
                        median=x.median(),
                        q1=x.quantile(0.25),
                        q3=x.quantile(0.75),
                    )
                )
    pd.DataFrame(codecs).to_csv(PUBLISHED_RESULTS_DIR / "audio_codecs.csv", index=False)
    return pd.DataFrame(rows)


def main() -> None:
    """Generate diagnostics outside the benchmark's official run directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--metadata", action="store_true")
    parser.add_argument("--all-models", action="store_true", help="compare every detector")
    parser.add_argument("--acoustics", action="store_true")
    args = parser.parse_args()
    root = store_root() / "quality" / "wild_audio"
    out = PUBLISHED_RESULTS_DIR
    items, transfer = shared(args.archive)
    models = transfer.model if args.all_models else [LEAD]
    expected = [root / ev / m for ev in DATASETS for m in models]
    if args.acoustics:
        expected.extend(root / ev / "conditions" for ev in DATASETS)
    if len({(folder / "revision").read_text() for folder in expected}) != 1:
        raise ValueError("worker revisions differ")
    pooling = pd.concat([from_windows(ev, model) for ev in DATASETS for model in models])
    old = align(manifest(OLD), read_scores(root / OLD / LEAD))
    ok = old[old.status == "ok"].copy()
    ok["n_windows"] = ok.windows.map(len)
    ok["score"] = ok.windows.map(np.mean)
    fresh = align(items, read_scores(root / NEW / LEAD))
    items["n_windows"] = fresh.windows.map(len)
    items["score"] = fresh.windows.map(np.mean)
    path, _ = published(LEAD, NEW)
    baseline = pd.read_parquet(args.archive / "runs" / path.name / "items.parquet")
    target = baseline.set_index("item_id").score.sort_index()
    if not np.allclose(items.score, target, atol=0.001, rtol=0):
        raise ValueError("2024 clip means disagree with archive")
    lengths = duration_checks(items)
    pooling.to_csv(out / "audio_pooling.csv", index=False)
    lengths.to_csv(out / "audio_pooling_length.csv", index=False)
    first = dilution(ok, 20261230)
    repeats = pd.concat([dilution(ok, seed) for seed in range(100)])
    sensitivity = repeats.groupby(["fake_windows", "pooling"]).tpr.agg(["min", "median", "max"])
    first.join(sensitivity, on=["fake_windows", "pooling"]).to_csv(
        out / "audio_dilution.csv", index=False
    )

    by_length(ok, items).to_csv(out / "audio_length.csv", index=False)
    if args.metadata:
        metadata(items, ok.copy()).to_csv(out / "audio_conditions.csv", index=False)
    if args.acoustics:
        acoustic_summary(items, ok).to_csv(out / "audio_acoustics.csv", index=False)
    transfer.to_csv(out / "audio_transfer.csv", index=False)
    items.groupby(["label", "votes"]).size().rename("clips").to_csv(out / "audio_votes.csv")


if __name__ == "__main__":
    main()

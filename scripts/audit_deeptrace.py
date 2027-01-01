"""Count gaps in private Deeptrace v4 metadata before E7 review. Never fetch media."""

import argparse
import csv
import io
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import PurePosixPath

import requests
from huggingface_hub import HfApi, get_token, hf_hub_url
from scipy.cluster.hierarchy import DisjointSet

REGION = {"AF", "BD", "BT", "IN", "LK", "MV", "NP", "PK"}
TRACKS = ("audio", "video")
LABELS = ("real", "fake", "unsure", "absent")
REQUIRED = {
    "item_id",
    "file_naming_convention",
    "file_hash_sha256",
    "collection_mode",
    "country",
    "spoken_language",
    "platform",
    "found_url",
    "original_source_url",
    "pair_id",
    "annotator_id",
    "label_audio",
    "label_video",
    "fake_segments",
    "duration_s",
    "withdrawn",
    "depicts_minor",
    "sexual_content",
    "privacy_risk",
    "legal_basis",
}
BUILD_FIELDS = {"subject_id", "source_subject_id", "near_duplicate_group", "split"}
Row = dict[str, str]


def read_annotations(stream: Iterable[str]) -> list[Row]:
    """Read a v4 research table, keeping no captions, names or free-text evidence."""
    reader = csv.DictReader(stream, strict=True)
    fields = reader.fieldnames or []
    if not REQUIRED.issubset(fields) or len(fields) != len(set(fields)):
        raise ValueError("expected a v4 research table with unique column names")
    rows = []
    for row in reader:
        if None in row or None in row.values() or not row["item_id"].strip():
            raise ValueError("malformed or unidentified annotation")
        rows.append({key: row.get(key, "").strip() for key in REQUIRED | BUILD_FIELDS})
    if not rows:
        raise ValueError("empty annotation table")
    return rows


def valid_spans(row: Row) -> bool:
    """Check supplied partial labels against the corresponding track and clip duration."""
    try:
        spans = json.loads(row["fake_segments"])
        duration = float(row["duration_s"])
        if not isinstance(spans, list) or not math.isfinite(duration):
            return False
        for span in spans:
            track, start, end = span["track"], span["start_s"], span["end_s"]
            if track not in TRACKS or row[f"label_{track}"] != "fake":
                return False
            if type(start) not in (int, float) or type(end) not in (int, float):
                return False
            if not 0 <= start < end <= duration:
                return False
        return True
    except (ValueError, KeyError, TypeError):
        return False


def source_groups(rows: list[Row], *, identities: bool = False) -> list[set[str]]:
    """Link exact copies, shared posts, originals and declared pairs transitively."""
    groups = DisjointSet(row["item_id"] for row in rows)
    seen = {}
    for row in rows:
        item = row["item_id"]
        digest = row["file_hash_sha256"].lower()
        keys = [
            ("url", row["found_url"]),
            ("url", row["original_source_url"]),
            # A fake's pair_id points to the real item, which has no pair_id itself.
            ("item", item),
            ("item", row["pair_id"]),
            ("near", row.get("near_duplicate_group")),
        ]
        if identities:
            keys.extend(("subject", row.get(k)) for k in ("subject_id", "source_subject_id"))
        if re.fullmatch("[0-9a-f]{64}", digest):
            keys.append(("sha256", digest))
        for key in keys:
            if key[1]:
                groups.merge(item, seen.setdefault(key, item))
    return groups.subsets()


def audit(rows: list[Row], files: set[tuple[str, str]]) -> dict[str, int]:
    """Return fixed count fields only. Even unanimous labels do not authorize scoring."""
    items = defaultdict(list)
    for row in rows:
        items[row["item_id"]].append(row)
    groups = source_groups(rows)
    splits = {item: {r.get("split") for r in reviews} for item, reviews in items.items()}
    counts = Counter(
        annotations=len(rows),
        items=len(items),
        annotator_ids=len({r["annotator_id"] for r in rows} - {""}),
        linked_groups=sum(len(g) > 1 for g in groups),
        items_in_linked_groups=sum(len(g) for g in groups if len(g) > 1),
    )
    for group in source_groups(rows, identities=True):
        assigned = {split for item in group for split in splits[item]}
        counts["groups_crossing_calibration_and_test"] += {"val", "test"} <= assigned
    for item, reviews in items.items():
        counts["missing_or_invalid_split"] += splits[item] not in ({"val"}, {"test"}, {"train"})
        counts["missing_subject"] += any(not r.get("subject_id") for r in reviews)
        versions = {(r["file_naming_convention"], r["file_hash_sha256"].lower()) for r in reviews}
        matched = len(versions) == 1 and versions <= files
        counts["file_unmatched_or_inconsistent"] += not matched
        counts["restricted_or_privacy_unknown"] += any(
            r["privacy_risk"] not in {"low", "medium"}
            or any(
                r[k].lower() != "false" for k in ("withdrawn", "depicts_minor", "sexual_content")
            )
            for r in reviews
        )
        counts["missing_provenance_or_out_of_scope"] += any(
            r["collection_mode"] != "found_in_wild"
            or r["country"] not in REGION
            or not (r["platform"] and r["found_url"] and r["legal_basis"])
            for r in reviews
        )
        counts["missing_spoken_language"] += any(not r["spoken_language"] for r in reviews)
        counts["missing_original"] += any(not r["original_source_url"] for r in reviews)
        counts["spans_supplied"] += any(r["fake_segments"] not in {"", "[]"} for r in reviews)
        counts["invalid_spans"] += any(r["fake_segments"] and not valid_spans(r) for r in reviews)
        reviewers = {r["annotator_id"] for r in reviews} - {""}
        two_reviewers = len(reviewers) >= 2
        counts["under_two_reviewers"] += not two_reviewers
        for track in TRACKS:
            labels = {r[f"label_{track}"] for r in reviews}
            for label in LABELS:
                counts[f"{track}_{label}"] += labels == {label}
            counts[f"{track}_disputed_or_invalid"] += len(labels) != 1 or not labels <= set(LABELS)
            for label in ("real", "fake"):
                agree = matched and two_reviewers and labels == {label}
                counts[f"{track}_{label}_matched_agreement"] += agree
    return dict(counts)


def audit_revision(repo: str, revision: str) -> dict[str, int]:
    """Stream only the annotation CSV. Match v4 filenames and hashes to Hub LFS metadata."""
    info = HfApi().dataset_info(repo, revision=revision, files_metadata=True, token=True)
    tables = [f.rfilename for f in info.siblings if f.rfilename.endswith(".csv")]
    if len(tables) != 1:
        raise ValueError("expected one annotation CSV")
    files = {
        (PurePosixPath(f.rfilename).name, f.lfs.sha256)
        for f in info.siblings
        if f.lfs and f.rfilename != tables[0]
    }
    url = hf_hub_url(repo, tables[0], repo_type="dataset", revision=info.sha)
    with requests.get(
        url, headers={"Authorization": f"Bearer {get_token()}"}, stream=True, timeout=30
    ) as response:
        response.raise_for_status()
        response.raw.decode_content = True
        rows = read_annotations(io.TextIOWrapper(response.raw, encoding="utf-8-sig"))
    return audit(rows, files)


def main() -> None:
    """Keep private paths, Hub errors and input values out of the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("revision", help="full commit hash of the authorized dataset")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.revision):
        parser.error("pin a full dataset revision")
    try:
        counts = audit_revision(args.repo, args.revision)
    except Exception as exc:
        raise SystemExit(f"Metadata audit failed ({type(exc).__name__})") from None
    print(json.dumps(counts, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

"""Source and identity links shared by the E7 audit and the frozen analysis."""

import re

from scipy.cluster.hierarchy import DisjointSet


def source_groups(rows: list[dict[str, str]], *, identities: bool = False) -> list[set[str]]:
    """Link exact copies, shared posts, originals and declared pairs transitively."""
    groups = DisjointSet(row["item_id"] for row in rows)
    seen = {}
    for row in rows:
        item = row["item_id"]
        digest = row["file_hash_sha256"].lower()
        keys = [
            ("url", row.get("found_url")),
            ("url", row.get("original_source_url")),
            # A fake's pair_id points to the real item, which has no pair_id itself.
            ("item", item),
            ("item", row.get("pair_id")),
            ("near", row.get("near_duplicate_group")),
            ("reviewed", row.get("source_group")),
        ]
        if identities:
            keys.extend(("subject", row.get(k)) for k in ("subject_id", "source_subject_id"))
        if re.fullmatch("[0-9a-f]{64}", digest):
            keys.append(("sha256", digest))
        for key in keys:
            if key[1]:
                groups.merge(item, seen.setdefault(key, item))
    return groups.subsets()

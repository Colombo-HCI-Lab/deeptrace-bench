"""E7 metadata checks use invented annotations, never media."""

import csv
import io
import json
from types import SimpleNamespace

import pytest

from scripts import audit_deeptrace as audit


def annotation(**updates):
    return {
        **dict.fromkeys(audit.REQUIRED, ""),
        "item_id": "clip-a",
        "annotator_id": "reviewer-a",
        "file_naming_convention": "a.mp4",
        "file_hash_sha256": "a" * 64,
        "duration_s": "6",
        "label_video": "real",
        "label_audio": "fake",
        "collection_mode": "found_in_wild",
        "platform": "other",
        "found_url": "https://example.org/source",
        "legal_basis": "public_post",
        "country": "LK",
        "spoken_language": "si",
        "withdrawn": "false",
        "privacy_risk": "medium",
        "depicts_minor": "false",
        "sexual_content": "false",
        **updates,
    }


FILES = {("a.mp4", "a" * 64)}


def test_track_agreement_needs_distinct_reviewers_and_the_same_file():
    rows = [annotation(), annotation()]
    counts = audit.audit(rows, FILES)
    assert counts["annotations"] == 2 and counts["items"] == counts["under_two_reviewers"] == 1
    assert counts["video_real_matched_agreement"] == 0
    rows[1].update(annotator_id="reviewer-b", label_audio="unsure")
    counts = audit.audit(rows, FILES)
    assert counts["video_real_matched_agreement"] == counts["audio_disputed_or_invalid"] == 1
    assert counts["audio_fake_matched_agreement"] == counts["audio_fake"] == 0
    rows[1]["file_hash_sha256"] = "b" * 64
    counts = audit.audit(rows, FILES)
    assert counts["file_unmatched_or_inconsistent"] == 1
    assert counts["video_real_matched_agreement"] == 0


def test_no_label_inheritance_or_private_values():
    rows = [
        annotation(label_video="fake", label_audio="absent", withdrawn="true"),
        annotation(item_id="clip-b", label_audio="unsure", depicts_minor="", country=""),
        annotation(
            item_id="clip-c", label_audio="private text", spoken_language="", privacy_risk="high"
        ),
    ]
    counts = audit.audit(rows, set())
    assert counts["audio_fake"] == counts["audio_real"] == 0
    assert (
        counts["audio_unsure"] == counts["audio_absent"] == counts["audio_disputed_or_invalid"] == 1
    )
    assert counts["file_unmatched_or_inconsistent"] == counts["restricted_or_privacy_unknown"] == 3
    assert counts["missing_provenance_or_out_of_scope"] == counts["missing_spoken_language"] == 1
    assert all(type(value) is int for value in counts.values())
    assert all(
        s not in json.dumps(counts) for s in ["clip-a", "reviewer-a", "private text", "example.org"]
    )


def test_source_links_are_transitive_and_empty_values_do_not_merge():
    rows = [annotation(item_id=x, file_hash_sha256=x * 64, found_url="") for x in "abcdef"]
    rows[0]["file_hash_sha256"] = rows[1]["file_hash_sha256"]
    rows[1]["found_url"] = rows[2]["original_source_url"] = "https://example.org/post"
    rows[3]["pair_id"] = rows[2]["item_id"]
    assert sorted(map(sorted, audit.source_groups(rows))) == [list("abcd"), ["e"], ["f"]]


@pytest.mark.parametrize(
    "track,start,end",
    [("video", 0, 1), ("audio", -1, 2), ("audio", 1, 1), ("audio", 0, 7), ("audio", True, 4)],
)
def test_spans_must_be_on_fake_track_within_duration(track, start, end):
    def span(t, a, b):
        return json.dumps([dict(track=t, start_s=a, end_s=b)])

    row = annotation(fake_segments=span(track, start, end))
    assert audit.audit([row], FILES)["invalid_spans"] == 1
    assert audit.valid_spans(annotation(fake_segments=span("audio", 0, 6)))
    assert not audit.valid_spans(annotation(fake_segments="{"))


def test_revision_only_requests_csv_and_checks_lfs(monkeypatch):
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=annotation().keys())
    writer.writeheader()
    writer.writerow(annotation())
    revision = "e" * 40
    files = [
        SimpleNamespace(rfilename="rows.csv", lfs=None),
        SimpleNamespace(rfilename="media/a.mp4", lfs=SimpleNamespace(sha256="a" * 64)),
    ]
    info = SimpleNamespace(sha=revision, siblings=files)
    monkeypatch.setattr(audit.HfApi, "dataset_info", lambda *a, **kw: info)
    monkeypatch.setattr(audit, "get_token", lambda: "fixture")
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        response = audit.requests.Response()
        response.status_code = 200
        response.raw = io.BytesIO(data.getvalue().encode("utf-8-sig"))
        return response

    monkeypatch.setattr(audit.requests, "get", get)
    counts = audit.audit_revision("example/test", revision)
    assert len(calls) == 1 and calls[0].endswith(f"/{revision}/rows.csv")
    assert counts["file_unmatched_or_inconsistent"] == 0
    files.append(SimpleNamespace(rfilename="extra.csv", lfs=None))
    with pytest.raises(ValueError, match="one annotation"):
        audit.audit_revision("example/test", revision)
    assert len(calls) == 1


def test_identity_and_near_duplicate_chain_bridges_calibration_and_test():
    rows = [
        annotation(item_id=x, file_hash_sha256=x * 64, found_url="", split="test") for x in "abc"
    ]
    rows[0].update(subject_id="one", split="val")
    rows[1].update(source_subject_id="one", near_duplicate_group="edit")
    rows[2].update(near_duplicate_group="edit", subject_id="two")
    counts = audit.audit(rows, FILES)
    assert counts["groups_crossing_calibration_and_test"] == 1
    assert counts["missing_subject"] == 1 and counts["missing_or_invalid_split"] == 0
    assert counts["items_in_linked_groups"] == 2
    rows[1]["source_subject_id"] = ""
    assert audit.audit(rows, FILES)["groups_crossing_calibration_and_test"] == 0


def test_malformed_tables_and_private_errors(monkeypatch):
    with pytest.raises(ValueError, match="v4"):
        audit.read_annotations(["item_id,score\n", "clip,0.5\n"])

    def unavailable(*args):
        raise ValueError("private source")

    monkeypatch.setattr(audit, "audit_revision", unavailable)
    monkeypatch.setattr("sys.argv", ["audit_deeptrace.py", "example/test", "a" * 40])
    with pytest.raises(SystemExit) as error:
        audit.main()
    assert str(error.value) == "Metadata audit failed (ValueError)"

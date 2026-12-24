"""Downloads are staged and checked before they reach their final path."""

from __future__ import annotations

import zipfile

import pytest
from pydantic import ValidationError

from deeptrace_bench import fetch
from deeptrace_bench.fetch import ChecksumMismatchError, ManualStepRequiredError, fetch_weight
from deeptrace_bench.registry import Access, WeightSpec


@pytest.fixture
def lock(tmp_path, monkeypatch):
    path = tmp_path / "weights.lock.yaml"
    monkeypatch.setattr(fetch, "LOCK_PATH", path)
    return path


def _serve(monkeypatch, payloads: dict[str, bytes]):
    """Make _download_weight write fixed bytes (a file, or a folder of files)."""

    def fake(spec, dest):
        if spec.kind == "gdrive_folder":
            dest.mkdir(parents=True)
            for name, data in payloads.items():
                (dest / name).write_bytes(data)
        else:
            dest.write_bytes(payloads[spec.name])

    monkeypatch.setattr(fetch, "_download_weight", fake)


def _spec(name="w.pth", kind="url"):
    if kind == "gdrive_folder":
        return WeightSpec(name=name, kind=kind, drive_id="x")
    return WeightSpec(name=name, kind=kind, url="https://example.invalid/w")


def test_html_page_never_reaches_the_final_path(tmp_path, lock, monkeypatch):
    _serve(monkeypatch, {"w.pth": b"  <!DOCTYPE html><html>quota exceeded</html>"})
    with pytest.raises(ManualStepRequiredError, match="HTML"):
        fetch_weight("m", _spec(), tmp_path / "weights", record=True)
    assert not (tmp_path / "weights" / "w.pth").exists()
    assert not lock.exists()


def test_mismatch_never_reaches_the_final_path(tmp_path, lock, monkeypatch):
    fetch.record_hash("m", "w.pth", "0" * 64)
    _serve(monkeypatch, {"w.pth": b"weights"})
    with pytest.raises(ChecksumMismatchError):
        fetch_weight("m", _spec(), tmp_path / "weights")
    assert not (tmp_path / "weights" / "w.pth").exists()


def test_good_download_is_recorded_then_rechecked(tmp_path, lock, monkeypatch):
    _serve(monkeypatch, {"w.pth": b"weights"})
    path = fetch_weight("m", _spec(), tmp_path / "weights", record=True)
    assert path.read_bytes() == b"weights"
    assert fetch.read_lock()["m"]["w.pth"] == fetch.sha256_file(path)
    path.write_bytes(b"tampered")
    with pytest.raises(ChecksumMismatchError):
        fetch_weight("m", _spec(), tmp_path / "weights")


def test_folder_weights_are_hashed_per_file(tmp_path, lock, monkeypatch):
    _serve(monkeypatch, {"a.pth": b"a", "b.pth": b"b"})
    fetch_weight("m", _spec("pretrained", "gdrive_folder"), tmp_path / "weights", record=True)
    assert set(fetch.read_lock()["m"]) == {"pretrained/a.pth", "pretrained/b.pth"}


@pytest.mark.parametrize("name", ["../escape.pth", "/abs/w.pth", "a/../../w.pth"])
def test_unsafe_weight_names_are_rejected(name):
    with pytest.raises(ValidationError, match="plain relative path"):
        WeightSpec(name=name, kind="url", url="https://example.invalid/w")


def test_unsafe_archive_names_are_rejected():
    with pytest.raises(ValidationError, match="plain relative path"):
        Access(kind="url", urls={"../x.zip": "https://example.invalid/x"})


def test_zip_members_cannot_escape(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../../escaped.txt", "x")
    dest = tmp_path / "dataset"
    dest.mkdir()
    with pytest.raises(ValueError, match="escapes"):
        fetch._extract(archive, dest)
    assert not (tmp_path / "escaped.txt").exists()


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    import io

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_a_zip_member_weight_is_read_out_and_pinned(tmp_path, lock, monkeypatch):
    import io

    from deeptrace_bench import remote_zip

    data = _zip_bytes({"pack/det.onnx": b"detector", "pack/other.onnx": b"big"})
    monkeypatch.setattr(
        remote_zip, "open_remote_zip", lambda url: zipfile.ZipFile(io.BytesIO(data))
    )
    spec = WeightSpec(
        name="det.onnx", kind="url", url="https://example.invalid/p.zip", member="pack/det.onnx"
    )
    path = fetch_weight("tool", spec, tmp_path / "weights", record=True)
    assert path.read_bytes() == b"detector"
    assert set(fetch.read_lock()["tool"]) == {"det.onnx"}


def test_a_host_without_ranges_falls_back_to_the_whole_archive(tmp_path, lock, monkeypatch):
    from deeptrace_bench import remote_zip

    def refuse(url):
        raise remote_zip.RangeNotSupportedError(url)

    def download(url, dest):
        dest.write_bytes(_zip_bytes({"det.onnx": b"detector"}))
        return dest

    monkeypatch.setattr(remote_zip, "open_remote_zip", refuse)
    monkeypatch.setattr(fetch, "download_url", download)
    spec = WeightSpec(
        name="det.onnx", kind="url", url="https://example.invalid/p.zip", member="det.onnx"
    )
    path = fetch_weight("tool", spec, tmp_path / "weights", record=True)
    assert path.read_bytes() == b"detector"
    assert not [p for p in path.parent.rglob("*") if p.is_file() and p != path]  # no archive


def test_a_snapshot_copies_matching_files_and_pins_each(tmp_path, lock, monkeypatch):
    import huggingface_hub

    files = {"config.json": b"{}", "model.safetensors": b"w", "flax_model.msgpack": b"skip"}

    def fake_download(repo, name, revision=None, **kwargs):
        path = tmp_path / "hf_cache" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[name])
        return str(path)

    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda repo, revision=None: list(files))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    spec = WeightSpec(
        name="clip",
        kind="hf_snapshot",
        repo="org/clip",
        revision="0" * 40,
        allow_patterns=["config.json", "*.safetensors"],
    )
    path = fetch_weight("m", spec, tmp_path / "weights", record=True)
    assert sorted(p.name for p in path.iterdir()) == ["config.json", "model.safetensors"]
    assert set(fetch.read_lock()["m"]) == {"clip/config.json", "clip/model.safetensors"}
    assert fetch.is_pinned("m", spec)


def test_a_split_archive_keeps_what_the_builder_labels_and_drops_its_parts(
    tmp_path, registry, monkeypatch
):
    import shutil
    import subprocess

    import numpy as np

    if shutil.which("zip") is None:
        pytest.skip("Info-ZIP's zip makes the split archive")
    rng = np.random.default_rng(0)
    src = tmp_path / "src"
    members = {}
    for rel in ["MD/EdgeTTS/hi/v/0.wav", "MD/EdgeTTS/hi/v/1.wav", "MD/EdgeTTS/en/v/2.wav"]:
        data = rng.integers(0, 256, 40_000, dtype=np.uint8).tobytes()
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_bytes(data)
        members[rel] = data
    subprocess.run(
        ["zip", "-q", "-s", "64k", "-r", str(tmp_path / "MD.zip"), "MD"], cwd=src, check=True
    )
    parts = sorted(tmp_path.glob("MD.z0*")) + [tmp_path / "MD.zip"]
    payloads = {p.name: p.read_bytes() for p in parts}
    payloads["CommonVoice.zip"] = _zip_bytes({"CommonVoice/hi/test/r.wav": b"real"})
    urls = {name: f"https://example.org/{name}" for name in payloads}
    config = registry.dataset("speechfake")
    config = config.model_copy(
        update={"access": config.access.model_copy(update={"urls": urls, "sha256": {}})}
    )
    fetched = []

    def fake_download(url, dest):
        fetched.append(dest.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payloads[dest.name])
        return dest

    monkeypatch.setattr(fetch, "download_url", fake_download)
    dest = tmp_path / "speechfake"
    fetch.fetch_dataset(config, dest)
    for rel in ["MD/EdgeTTS/hi/v/0.wav", "MD/EdgeTTS/hi/v/1.wav"]:
        assert (dest / rel).read_bytes() == members[rel]
    assert not (dest / "MD/EdgeTTS/en").exists()
    assert (dest / "CommonVoice/hi/test/r.wav").read_bytes() == b"real"
    assert not any((dest / p.name).exists() for p in parts)
    fetched.clear()
    fetch.fetch_dataset(config, dest)  # extracted: the parts aren't fetched again
    assert fetched == []


def test_an_hf_dataset_extracts_its_archives_in_place(tmp_path, registry, monkeypatch):
    import huggingface_hub

    member = "RealVideo-RealAudio/African/men/id00076/00109.mp4"

    snapshots = []

    def fake_snapshot(repo_id, repo_type, revision, allow_patterns, local_dir):
        assert allow_patterns == ["zips/*.zip"]
        snapshots.append(repo_id)
        for name in archives:
            (local_dir / name).parent.mkdir(exist_ok=True)
            with zipfile.ZipFile(local_dir / name, "w") as zf:
                if name == "zips/realvideo-realaudio__african.zip":
                    zf.writestr(member, b"x")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    config = registry.dataset("fakeavceleb")
    archives = config.access.archives
    assert len(archives) == 21
    dest = tmp_path / "fakeavceleb"
    dest.mkdir()
    fetch.fetch_dataset(config, dest)
    assert (dest / member).read_bytes() == b"x"
    assert not any((dest / name).exists() for name in archives)  # each zip goes once unpacked
    fetch.fetch_dataset(config, dest)  # the markers make a second fetch skip the snapshot
    assert len(snapshots) == 1 and (dest / member).read_bytes() == b"x"
    with pytest.raises(ValidationError):
        Access(kind="hf", repo="a/b", archives=["../escape.zip"])


def test_an_archive_published_in_parts_is_joined_then_extracted(tmp_path, registry, monkeypatch):
    import huggingface_hub

    member = "drive/MyDrive/deepfakes_dataset_10sec/Fold1/real/video5_1.mp4"

    def fake_snapshot(local_dir, **_):
        whole = local_dir / "whole.zip"
        with zipfile.ZipFile(whole, "w") as zf:
            zf.writestr(member, b"clip")
        data = whole.read_bytes()
        whole.unlink()
        for i in range(3):
            step = len(data) // 3 + 1
            (local_dir / f"INDIFACE.zip.00{i + 1}").write_bytes(data[i * step : (i + 1) * step])

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    dest = tmp_path / "indiface"
    dest.mkdir()
    fetch.fetch_dataset(registry.dataset("indiface"), dest)
    assert (dest / member).read_bytes() == b"clip"
    assert not list(dest.glob("INDIFACE.zip*"))

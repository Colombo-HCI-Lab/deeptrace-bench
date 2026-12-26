"""List the AV-Deepfake1M clips AVH-Align trained on, so its evaluation can leave them out.

    uv run scripts/seen_clips.py

AVH-Align's repo publishes the 45,000 real videos it trained on and the 5,000 that decided when to
stop. AV-Deepfake1M edits each real clip into several fakes and puts them in different splits, so
the validation split holds fakes made from those very clips. Every item of a listed clip counts as
seen. Writes ``splits/avh_align_av_deepfake1m.txt`` under ``DTB_ROOT``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from deeptrace_bench.paths import dtb_root
from deeptrace_bench.registry import Registry
from deeptrace_bench.upstream import checkout_dir


def seen_clips(metadata: Path) -> list[str]:
    """Item id prefixes (``av_deepfake1m/val/<speaker>/<video>/<clip>``) of the listed clips."""
    clips = set()
    for name in ("train_metadata.csv", "val_metadata.csv"):
        with (metadata / name).open() as handle:
            clips |= {row["path"].rsplit("/", 1)[0] for row in csv.DictReader(handle)}
    return [f"av_deepfake1m/val/{clip}" for clip in sorted(clips)]


def main() -> int:
    """Write the list."""
    model = Registry.load().model("avh_align")
    out = dtb_root() / next(t.items_file for t in model.training_data if t.items_file)
    clips = seen_clips(checkout_dir(model.upstream) / "av1m_metadata")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(clips) + "\n")
    print(f"{len(clips)} clips in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

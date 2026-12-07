"""Check that a change to preprocess.py leaves every dataset image's canonical image unchanged.

Before the change:  python cache_identity.py record HASHES_JSON
After rebuilding the caches:  python cache_identity.py compare HASHES_JSON OUT_JSON
Run from the repository root. Records SHA-256 of every cached PNG and of each index's
measurements, for every canvas under data/cache/.
"""

import hashlib
import json
import sys
from pathlib import Path

CACHE = Path("data/cache")


def snapshot() -> dict:
    out = {}
    for cache in sorted(p for p in CACHE.iterdir() if p.is_dir()):
        index = json.loads((cache / "index.json").read_text())
        out[cache.name] = {
            "preprocess_hash": index["preprocess"],
            "measurements": {
                sha: hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
                for sha, record in index["images"].items()
            },
            "images": {
                sha: hashlib.sha256((cache / f"{sha}.png").read_bytes()).hexdigest()
                for sha, record in index["images"].items()
                if "failed" not in record
            },
        }
    return out


def main() -> None:
    mode, hashes = sys.argv[1], Path(sys.argv[2])
    if mode == "record":
        hashes.write_text(json.dumps(snapshot()))
        return
    before, after = json.loads(hashes.read_text()), snapshot()
    report = {}
    for canvas, old in before.items():
        new = after[canvas]
        both = old["images"].keys() & new["images"].keys()
        changed = sorted(k for k in both if new["images"][k] != old["images"][k])
        report[canvas] = {
            "preprocess_hash_before": old["preprocess_hash"],
            "preprocess_hash_after": new["preprocess_hash"],
            "canonical_images_compared": len(both),
            "canonical_images_changed": len(changed),
            # A file left over from an earlier manifest, not in either index.
            "only_before": len(old["images"].keys() - both),
            "only_after": len(new["images"].keys() - both),
            "changed": changed[:20],
            # A snapshot recorded before this field existed holds no per-image measurements.
            "measurements_changed": sum(
                old["measurements"][k] != new["measurements"][k] for k in both
            )
            if "measurements" in old
            else None,
        }
    Path(sys.argv[3]).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

"""Unpack external ONNX weights and verify the restored SHA-256 checksums."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def restore_file(source, target, entry, block_bytes):
    target.parent.mkdir(parents=True, exist_ok=True)
    if entry["encoding"] == "raw":
        shutil.copyfile(source, target)
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256")
    elif entry["encoding"] == "byte-shuffle-gzip-v1":
        digest = hashlib.sha256()
        with gzip.open(source, "rb") as stream, target.open("wb") as output:
            remaining = entry["bytes"]
            while remaining:
                count = min(remaining, block_bytes)
                block = stream.read(count)
                if len(block) != count:
                    raise ValueError(f"Truncated packed file: {source}")
                aligned = count // 4 * 4
                restored = np.frombuffer(block[:aligned], dtype=np.uint8).reshape(4, -1).T.tobytes()
                restored += block[aligned:]
                output.write(restored)
                digest.update(restored)
                remaining -= count
            if stream.read(1):
                raise ValueError(f"Oversized packed file: {source}")
    else:
        raise ValueError(f"Unsupported encoding: {entry['encoding']}")
    if target.stat().st_size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"Restored file checksum mismatch: {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timestamps", action="store_true", help="Also restore the optional word timestamp files")
    args = parser.parse_args()
    config = json.loads((args.source / "config.json").read_text())
    bundle = config["onnx_bundle"]
    if bundle["storage_block_bytes"] != 1024 * 1024:
        raise ValueError("Unsupported storage block size")
    files = dict(bundle["files"])
    if args.timestamps:
        if "word_timestamps" not in bundle:
            parser.error("This model does not provide word timestamps.")
        files.update(bundle["word_timestamps"]["files"])
    else:
        bundle.pop("word_timestamps", None)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, entry in files.items():
        # Reject absolute paths and traversal before reading or writing files.
        for path in (name, entry["asset"]):
            if Path(path).is_absolute() or ".." in Path(path).parts:
                raise ValueError(f"Unsafe bundle path: {path}")
        source = args.source / entry["asset"]
        with source.open("rb") as stream:
            packed_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if source.stat().st_size != entry["asset_bytes"] or packed_hash != entry["asset_sha256"]:
            raise ValueError(f"Packed file checksum mismatch: {source}")
        restore_file(source, args.output / name, entry, bundle["storage_block_bytes"])
        entry.update(asset=name, encoding="raw", asset_bytes=entry["bytes"], asset_sha256=entry["sha256"])
        print("Verified", name, flush=True)
    # Retain portable model metadata beside the restored graphs for downstream tools.
    (args.output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    for name in ("tokenizer_config.json", "special_tokens_map.json", "preprocessor_config.json", "processor_config.json",
                 "generation_config.json", "LICENSE", "NOTICE.md"):
        shutil.copyfile(args.source / name, args.output / name)


if __name__ == "__main__":
    main()

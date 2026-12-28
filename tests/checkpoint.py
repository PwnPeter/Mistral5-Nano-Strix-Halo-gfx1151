#!/usr/bin/env python3
"""checkpoint.py OUTPUT_DIR

Write a checkpoint directory with the real metadata of mistralai/NemoChonk-Nano-95B-A7B-Preview (revision 9cd610c):
params.json, tekken.json, the index, and four shards with the real safetensors headers and the real size. The tensor
data is a hole in each file, so 63.3 GB take 45 MB on the disk.
"""
import gzip
import json
import pathlib
import struct
import sys

SOURCE = pathlib.Path(__file__).resolve().parent / "deps/model"


def main(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(SOURCE.glob("*.gz")):
        data = gzip.decompress(path.read_bytes())
        if not path.name.startswith("header-"):
            (out / path.stem).write_bytes(data)
            continue
        size = struct.unpack("<Q", data[:8])[0]
        tensors = json.loads(data[8:8 + size])
        end = max(t["data_offsets"][1] for name, t in tensors.items() if name != "__metadata__")
        with (out / f"consolidated-0000{path.name[7]}-of-00004.safetensors").open("wb") as file:
            file.write(data)
            file.truncate(8 + size + end)


if __name__ == "__main__":
    main(*sys.argv[1:])

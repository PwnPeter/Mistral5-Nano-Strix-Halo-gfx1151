#!/usr/bin/env python3
"""Compare 512 raw greedy token IDs across isolated runs on loopback.

Use --mode ar first. Supply a JSON array of prompt IDs to every run.
Only cumulative fingerprints are kept in the private baseline file.
"""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import struct
import time


DEPTH = {"ar": 0, "mtp": 5, "dflash": 15, "hybrid": 15}


def valid_ids(tokens):
    return isinstance(tokens, list) and bool(tokens) and all(type(t) is int and 0 <= t < 262144 for t in tokens)


def fingerprints(prompt, generated):
    if not valid_ids(prompt):
        raise ValueError("invalid prompt ID list")
    if not valid_ids(generated) or len(generated) != 512:
        raise ValueError("EXACT_512 requires 512 valid completion IDs")
    digest = hashlib.sha256(struct.pack(f"<{len(prompt)}I", *prompt))
    marks = [digest.hexdigest()]
    for token in generated:
        digest.update(struct.pack("<I", token))
        marks.append(digest.hexdigest())
    return marks


def compare(reference, candidate):
    if len(reference) != 513 or len(candidate) != 513:
        raise ValueError("incomplete EXACT_512 fingerprint file")
    if reference[0] != candidate[0]:
        raise ValueError("different prompt IDs")
    for pos, (expected, actual) in enumerate(zip(reference[1:], candidate[1:]), 1):
        if expected != actual:
            raise ValueError(f"EXACT_512 first mismatch at generated position {pos}")


def run(mode, ids, reference, port):
    if not valid_ids(ids):
        raise ValueError("expected an array of prompt token IDs")
    body = {"prompt": ids, "temperature": 0, "seed": 1, "max_tokens": 512,
            "return_token_ids": True, "spec": DEPTH[mode], "stream": False}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    try:
        start = time.monotonic()
        conn.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
        reply = conn.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"completion failed with HTTP {reply.status}")
        choices = json.loads(reply.read())["choices"]
        elapsed = time.monotonic() - start
    finally:
        conn.close()
    if len(choices) != 1:
        raise ValueError("expected one completion")
    marks = fingerprints(ids, choices[0]["token_ids"])
    if mode == "ar":
        with os.fdopen(os.open(reference, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
            json.dump(marks, out)
        print(f"AR baseline saved, 512 IDs in {elapsed:.3f} s")
    else:
        compare(json.loads(reference.read_text()), marks)
        print(f"PASS EXACT_512 {mode} equals AR, 512 IDs in {elapsed:.3f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=DEPTH)
    parser.add_argument("--ids", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--port", type=int, default=18028)
    args = parser.parse_args()
    run(args.mode, json.loads(args.ids.read_text()), args.reference, args.port)

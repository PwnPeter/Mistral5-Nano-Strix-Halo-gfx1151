"""Generate local Python reference vectors for the two optional Rust corpus readers.

These are synthetic cases. The upstream Python recordings are distributed separately.
Use a new private directory and delete it after replay.
"""
import json
from itertools import product
from pathlib import Path
import sys


def chat():
    # Exhaust every division of the Tekken close marker over two text pieces.
    tag = "[/THINK]"
    for i in range(len(tag)):
        for answer in ("    return 42", "é", '{"ok":true}'):
            yield {"kind": "session:think_splitter", "in": {},
                   "init": {"enabled": True, "end": tag, "end_id": None},
                   "ops": [
                       {"op": "feed", "args": {"text": "x" + tag[:i], "token": None}, "out": ["x", ""]},
                       {"op": "feed", "args": {"text": tag[i:] + "\n" + answer, "token": None},
                        "out": ["", answer], "state": {"reasoning": "x", "answer": answer}}]}
    # With a token-aware splitter, a literal marker must never end the span.
    for token in (0, 34, 999, 65536, 262143):
        yield {"kind": "session:think_splitter", "in": {},
               "init": {"enabled": True, "end": tag, "end_id": 35},
               "ops": [
                   {"op": "feed", "args": {"text": tag, "token": token}, "out": [tag, ""]},
                   {"op": "feed", "args": {"text": tag, "token": 35}, "out": ["", ""]},
                   {"op": "feed", "args": {"text": "\n  x", "token": 120}, "out": ["", "  x"],
                    "state": {"reasoning": tag, "answer": "  x"}}]}
    # Exercise short windows, reservation cutovers and integer overflow boundaries.
    limits = (1, 2, 7, 8, 15, 16, 255, 256, 341, 342, 512, 4095, 4096,
              6826, 6827, 8192, 100000, 262144, 2**63 - 1)
    for n, room in product(limits, (None, 0, 1, 2, 16, 256, 1024)):
        reserved = max(2, min(n // 4, 1024), n * 15 // 100) if room is None else room
        args = {"max_tokens": n, "room": room}
        yield {"kind": "answer_room", "in": args, "out": reserved}
        for minimum, budget in product((0, 1, 8, 256), (None, 0, 1, 512)):
            skip = not budget and reserved > 0 and minimum > 0 and n < minimum + reserved
            yield {"kind": "skips_thinking", "in": dict(args, minimum=minimum, budget=budget), "out": skip}


def structured():
    def case(value, **expected):
        return {"fn": "json_values.history_arguments",
                "args": {"field": "messages", "value": value}, **expected}

    for value in (None, "", " ", "\n", "\t"):
        yield case(value, result={})
    for i, size in product((0, 34, 35, 999, 65536, 262143), (0, 1, 7, 8, 15, 16, 32, 512)):
        data = {"anchor": i, "args": {"s": "λ" * size, "flags": [None, False, True]}}
        text = json.dumps(data, ensure_ascii=False)
        yield case(data, result=data)
        # Truncation immediately before closing delimiters is recoverable.
        for cut in range(4):
            yield case(text[:len(text) - cut], result=json.loads(text))
    for text in ("[]", "[1]", "false", "null", "42", '"x"'):
        yield case(text, error={"type": "ApiError", "status": 400, "param": "messages",
                                "message": "Tool arguments must be a JSON object."})
    for text in ('{"x":0,"x":1}', '{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}'):
        yield case(text, error={"type": "ApiError", "status": 400, "param": "messages",
                                "message": "Tool arguments must contain valid JSON without duplicate fields."})


def main(root):
    for generate in (chat, structured):
        folder = root / generate.__name__
        folder.mkdir(parents=True, exist_ok=False)
        with (folder / "cases-wave15.jsonl").open("x", encoding="utf-8") as output:
            for count, item in enumerate(generate(), 1):
                print(json.dumps(item, ensure_ascii=False), file=output)
        print(generate.__name__, count)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

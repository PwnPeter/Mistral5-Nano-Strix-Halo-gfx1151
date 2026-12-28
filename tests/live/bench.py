#!/usr/bin/env python3
"""Contract, speed, recall and scoring checks of a running server. It needs only the Python standard library.

usage: bench.py [--port 18028] [--text DIR] [--out FILE] [--max-tokens N] [smoke] [pp] [c1] [c4] [long] [long4] [score]
       bench.py [--port 18028] [--text-out DIR] [--rows N ...] [corpus] [curve]
Each prompt starts with random tokens or a random line, so the prefix cache cannot serve it. "corpus" writes token IDs
for the PPL gate to --text-out. "curve" measures the passes of a server with --dflash. The exit status is 1 if a check
fails.
"""
import argparse
import base64
import concurrent.futures
import http.client
import json
import math
import pathlib
import secrets
import statistics
import struct
import time
import zlib

PROMPTS = {
    "prose": "Write a long essay on how rivers shaped the first cities. Use full paragraphs.",
    "code": "Write a complete C++20 thread pool with futures, cancellation and unit tests. Explain each part.",
}
NEEDLE = "The access code of the north gate is KESTREL-7413."
TESTS = ["smoke", "pp", "c1", "c4", "long", "long4", "score"]
EXTRA = ["corpus", "curve"]
EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "The weather in a city.", "strict": True,
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"],
                   "additionalProperties": False}}}


def png(red, green, blue, size=224):
    """An image of one color."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = (b"\0" + bytes([red, green, blue]) * size) * size
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


class Server:
    def __init__(self, port):
        self.port = port

    def get(self, path, host=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        conn.request("GET", path, headers={"Host": host or f"127.0.0.1:{self.port}"})
        reply = conn.getresponse()
        return reply.status, reply.read().decode()

    def post(self, path, body, on_event=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3600)
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        reply = conn.getresponse()
        if reply.status != 200:
            raise SystemExit(f"{path}: HTTP {reply.status}: {reply.read()[:500].decode()}")
        if not on_event:
            return json.loads(reply.read())
        for line in reply:
            if line.startswith(b"data: {"):
                on_event(json.loads(line[6:]))

    def tokens(self, text):
        return self.post("/tokenize", {"content": text, "add_special": False})["tokens"]

    def complete(self, ids, **options):
        ids = [secrets.randbelow(90000) + 1000 for _ in range(8)] + ids[8:]
        return self.post("/v1/completions", {"prompt": ids, "max_tokens": 1, "temperature": 0, **options})

    def chat(self, content, effort, max_tokens, **options):
        """One streamed reply: its text, the wall times and the server's own timings."""
        out = {"text": "", "reasoning": "", "start": time.monotonic(), "first": None}

        def event(packet):
            if "error" in packet:
                raise SystemExit(f"the server ended a stream: {packet['error']}")
            out["usage"] = packet.get("usage") or out.get("usage")
            out["timings"] = packet.get("timings") or out.get("timings")
            for choice in packet.get("choices", []):
                delta = choice.get("delta", {})
                out["text"] += delta.get("content") or ""
                out["reasoning"] += delta.get("reasoning_content") or ""
                if out["first"] is None and (delta.get("content") or delta.get("reasoning_content")):
                    out["first"] = time.monotonic()
                out["finish"] = choice.get("finish_reason") or out.get("finish")

        if isinstance(content, str):
            content = f"[{secrets.token_hex(8)}]\n{content}"
        body = {"messages": [{"role": "user", "content": content}], "stream": True,
                "stream_options": {"include_usage": True}, "reasoning_effort": effort, **options}
        if max_tokens:
            body["max_tokens"] = max_tokens
        self.post("/v1/chat/completions", body, event)
        out["end"] = time.monotonic()
        out["n"] = out["usage"]["completion_tokens"]
        out["rate"] = (out["n"] - 1) / (out["end"] - (out["first"] or out["start"]))
        return out


def smoke(server, check):
    """Each route and feature of the serving contract once."""
    status, body = server.get("/health")
    health = json.loads(body)
    check("health", status == 200 and health["status"] == "ok", sessions=health.get("sessions"), context=health.get("context"))
    check("models", json.loads(server.get("/v1/models")[1])["data"])
    check("version", json.loads(server.get("/v1/crucible/version")[1])["version"], commit=json.loads(server.get("/v1/crucible/version")[1])["commit"])
    metrics = server.get("/metrics")[1]
    check("metrics", all(f"crucible_{name}" in metrics for name in ("active_requests", "queued_requests", "sessions")))
    check("host list", server.get("/health", "not-listed.example")[0] == 403)
    check("tokenize", all(type(i) is int for i in server.tokens("Hello, world")))
    question = [{"role": "user", "content": "What is 17 * 23? End with the number."}]
    prompts = [server.post("/apply-template", {"messages": question, "reasoning_effort": e})["prompt"] for e in EFFORTS]
    check("template", all("17 * 23" in p for p in prompts), efforts=len(prompts))
    # The template of this model has no level without reasoning: "none" gives "low", and the model decides if it thinks.
    replies = {effort: server.chat(question[0]["content"], effort, 8192) for effort in EFFORTS}
    for effort, r in replies.items():
        check(f"chat {effort}", "391" in r["text"] and "THINK]" not in r["text"] and r["finish"] == "stop", tokens=r["n"],
              reasoning=len(r["reasoning"]))
    check("reasoning_content", any(r["reasoning"] for r in replies.values()))
    call = server.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "What is the weather in Paris?"}],
                                                "tools": [WEATHER], "tool_choice": "required", "max_tokens": 4096})["choices"][0]
    arguments = [json.loads(c["function"]["arguments"]) for c in call["message"].get("tool_calls") or []]
    check("strict tool", call["finish_reason"] == "tool_calls" and arguments and all(set(a) == {"city"} for a in arguments), calls=arguments)
    image = "data:image/png;base64," + base64.b64encode(png(220, 20, 20)).decode()
    r = server.chat([{"type": "text", "text": "Which color fills this image? Answer with one word."},
                     {"type": "image_url", "image_url": {"url": image}}], "none", 64)
    check("vision", "red" in r["text"].lower(), text=r["text"][:40])


def passes(timings):
    rounds = timings.get("draft_rounds")
    if not rounds:
        return {}
    return {"tokens_per_pass": round(timings["predicted_n"] / rounds, 2), "ms_per_pass": round(timings["predicted_ms"] / rounds, 1)}


def curve(times):
    """The option curve= of CRUCIBLE_DRAFT_CHAIN from {rows: ms of a pass with its draft}: straight lines between the rows."""
    def at(rows):
        low = max((r for r in times if r <= rows), default=min(times))
        high = min((r for r in times if r >= rows), default=max(times))
        return times[low] + (times[high] - times[low]) * (rows - low) / max(1, high - low)
    # The first value is the time of a draft. The engine only uses its sum with one of the others.
    return "curve=" + ":".join(["0.1", *(f"{at(rows) - .1:.1f}" for rows in range(1, 17))])


def text_of(folder, patterns, size):
    """The first bytes of the files that match, in a fixed order."""
    text = ""
    for path in sorted(p for pattern in patterns for p in folder.rglob(pattern) if p.is_file()):
        text += path.read_text(errors="ignore") + "\n"
        if len(text) > size:
            break
    return text[:size]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tests", nargs="*", help=f"{' '.join(TESTS)} (default: all of these), or {' '.join(EXTRA)}")
    parser.add_argument("--port", type=int, default=18028)
    parser.add_argument("--text", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent / "../../crucible")
    parser.add_argument("--out", type=pathlib.Path, help="also write one JSON line for each result")
    parser.add_argument("--max-tokens", type=int, default=0, help="cap of c1 and c4 replies (default: none)")
    parser.add_argument("--rows", type=int, nargs="*", help="prompt sizes of pp, or rows of a pass for curve")
    parser.add_argument("--text-out", type=pathlib.Path, default=pathlib.Path("."), help="folder for corpus")
    args = parser.parse_args()
    server, tests = Server(args.port), args.tests or TESTS
    if unknown := set(tests) - {*TESTS, *EXTRA}:
        parser.error(f"unknown test: {sorted(unknown)}")

    def show(test, **row):
        print(f"{test:<6}", "  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
        if args.out:
            with args.out.open("a") as file:
                print(json.dumps({"test": test, **row}), file=file)

    failed = False

    def check(name, ok, **row):
        nonlocal failed
        failed |= not ok
        show("smoke", name=name, result="ok" if ok else "FAILED", **row)

    if "smoke" in tests:
        smoke(server, check)
    text = text_of(args.text, ["*.md"], 1_500_000)
    if "corpus" in tests:
        for name, patterns in {"prose": ["*.md"], "code": ["*.h", "*.rs"]}.items():
            ids = server.tokens(text_of(args.text, patterns, 60_000))[:4097]
            (args.text_out / f"{name}.txt").write_text(" ".join(map(str, ids)))
            show("corpus", name=name, tokens=len(ids))
    if "pp" in tests:
        ids = server.tokens(text)
        for n in args.rows or [6500, 25600, 51200, 100000]:
            start = time.monotonic()
            timings = server.complete((ids * (n // len(ids) + 1))[:n])["timings"]
            show("pp", tokens=timings["prompt_n"], cached=timings["cache_n"], tok_s=round(timings["prompt_per_second"]),
                 wall_s=round(time.monotonic() - start, 2))
    if "curve" in tests:
        times = {}
        for rows in args.rows or [2, 4, 6, 8, 9, 12, 16]:
            timings = server.chat(PROMPTS["prose"], "low", 400, spec=rows - 1)["timings"]
            times[rows] = timings["predicted_ms"] / timings["draft_rounds"]
            show("curve", rows=rows, **passes(timings))
        show("curve", CRUCIBLE_DRAFT_CHAIN=curve(times))
    if "c1" in tests:
        for name, prompt in PROMPTS.items():
            for effort in ("max", "low"):
                r = server.chat(prompt, effort, args.max_tokens)
                show("c1", prompt=name, effort=effort, tokens=r["n"], tok_s=round(r["rate"], 1), finish=r["finish"], **passes(r["timings"]))
    if "c4" in tests:
        for name, prompt in PROMPTS.items():
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                rs = list(pool.map(lambda i: server.chat(f"{prompt} Variant {i}.", "low", args.max_tokens or 1024), range(4)))
            # Only the time in which all four decode.
            begin, end = max(r["first"] for r in rs), min(r["end"] for r in rs)
            tokens = sum(r["rate"] * (end - begin) for r in rs)
            wall = max(r["end"] for r in rs) - min(r["start"] for r in rs)
            show("c4", prompt=name, tokens=sum(r["n"] for r in rs), tok_s=round(tokens / (end - begin), 1),
                 tok_s_with_prefill=round(sum(r["n"] for r in rs) / wall, 1))
    if {"long", "long4"} & set(tests):
        size = int(len(text) * min(1, 100_000 / len(server.tokens(text))))
        cut = text.find("\n", int(size * .37))
        body = f"{text[:cut]}\n{NEEDLE}\n{text[cut:size]}\n\nFirst give the access code of the north gate. Then summarize the text in 600 words."
    if "long" in tests:
        r = server.chat(body, "low", 2048)
        found = "KESTREL-7413" in r["text"]
        failed |= not found
        show("long", prompt=r["usage"]["prompt_tokens"], tokens=r["n"], tok_s=round(r["rate"], 1),
             needle="found" if found else "MISSING", **passes(r["timings"]))
    if "long4" in tests:
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            rs = list(pool.map(lambda _: server.chat(body, "low", 2048), range(4)))
        needles, waits = sum("KESTREL-7413" in r["text"] for r in rs), [r["first"] - r["start"] for r in rs]
        failed |= needles != 4
        prompt, tokens = sum(r["usage"]["prompt_tokens"] for r in rs), sum(r["n"] for r in rs)
        show("long4", prompt=prompt, tokens=tokens, pp_agg=round(prompt / max(waits)), ttft_s=[round(w, 1) for w in sorted(waits)],
             tok_s=round(tokens / max(r["end"] - r["first"] for r in rs), 1), needles=f"{needles}/4")
    if "score" in tests:
        ids, times = server.tokens("Question: Which planet is the largest? A) Mars B) Jupiter C) Venus D) Earth\nAnswer:"), []
        letters = {server.tokens(f" {letter}")[0]: letter for letter in "ABCD"}
        for _ in range(20):
            start = time.monotonic()
            choice = server.complete([1000] * 8 + ids, logprobs=True, top_logprobs=20)["choices"][0]
            times.append(time.monotonic() - start)
            top = choice["logprobs"]["content"][0]["top_logprobs"]
            ok = len(top) == 20 and all(t["logprob"] <= 0 for t in top) and letters.get(top[0]["token_id"]) == "B"
            failed |= not ok
        show("score", median_s=round(statistics.median(times), 3), result="ok" if ok else "FAILED",
             **{letters[t["token_id"]]: round(math.exp(t["logprob"]), 4) for t in top if t["token_id"] in letters})
    return failed


if __name__ == "__main__":
    raise SystemExit(main())

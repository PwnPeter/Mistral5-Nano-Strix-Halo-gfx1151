#!/usr/bin/env python3
"""test_bench.py CRUCIBLE_BINARY SCRIPTED_PLUGIN

Run every test of bench.py against the real server binary, with the documented arguments. The model needs the GPU, so
scripted_plugin.cc replays its answers. Then wrong answers must make bench.py fail.
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import bench
import checkpoint

PORT = 18028
THINK, END_THINK, TOOL_CALLS, ARGS, EOS = 34, 35, 9, 32, 2


def run(*tests, out):
    """The exit status and the result lines of bench.py."""
    out.unlink(missing_ok=True)
    done = subprocess.run([sys.executable, HERE / "bench.py", "--port", str(PORT), "--out", out, "--text-out", out.parent, *tests],
                          capture_output=True, text=True)
    print(done.stdout + done.stderr, end="")
    return done.returncode, [json.loads(line) for line in out.read_text().splitlines()]


def main(binary, plugin):
    with tempfile.TemporaryDirectory(dir="/private/tmp", prefix="nano.") as folder:
        folder = pathlib.Path(folder)
        checkpoint.main(folder / "model")
        (folder / "lib").mkdir()
        (folder / "lib/libcrucible_nemochonk.so").symlink_to(pathlib.Path(plugin).resolve())
        answers, out = folder / "answers", folder / "out.jsonl"
        env = {**os.environ, "CRUCIBLE_PLUGIN_DIR": str(folder / "lib"), "SCRIPTED_ANSWERS": str(answers)}
        command = [binary, "serve", folder / "model", "--port", str(PORT), "--streams", "4", "--ctx", "262144", "--fit", "off",
                   "--host-reserve-mib", "12288", "--vision", "--thinking-loop-guard", "on", "--end-of-turn-guard", "on",
                   "--thinking-answer-room", "auto", "--default-max-tokens", "max", "--default-thinking", "on", "--no-update-check",
                   "--allowed-host", f"127.0.0.1:{PORT}", "--allowed-host", f"localhost:{PORT}"]
        with (folder / "log").open("w") as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=log)
        try:
            server = bench.Server(PORT)
            for _ in range(600):
                try:
                    if process.poll() is not None or server.get("/health")[0] == 200:
                        break
                except OSError:
                    time.sleep(.2)
            assert process.poll() is None, (folder / "log").read_text()

            def script(**changes):
                """Answers for the prompts of bench.py: a trigger is the inner tokens of a phrase."""
                words = {"number": "391", "color": "Red", "code": "The code is KESTREL-7413.", "letter": " B"} | changes
                essay = server.tokens(bench.text_of(HERE.parents[1] / "crucible/docs", ["*.md"], 9000))[:1500]
                thought = [THINK, *server.tokens("17 * 23 = 340 + 51"), END_THINK]
                call = [TOOL_CALLS, *server.tokens("get_weather"), ARGS, *server.tokens('{"city": "Paris"}')]
                rules = {"the access code of the north gate. Then summarize": server.tokens(words["code"]) + essay,
                         "What is 17 * 23? End with": thought + server.tokens(words["number"]),
                         "What is the weather in Paris": call,
                         "Which planet is the largest? A": server.tokens(words["letter"]),
                         "Which color fills this image": server.tokens(words["color"])}
                lines = [(server.tokens(phrase)[1:-1], answer) for phrase, answer in rules.items()] + [([], essay)]
                answers.write_text("\n".join(" ".join(map(str, [*trigger, ":", *answer, EOS])) for trigger, answer in lines))

            script()
            status, rows = run(*bench.TESTS, "corpus", out=out)
            assert status == 0, "bench.py failed on correct answers"
            by = {test: [r for r in rows if r["test"] == test] for test in [*bench.TESTS, "corpus"]}
            assert {t: len(r) for t, r in by.items()} == {"smoke": 17, "pp": 4, "c1": 4, "c4": 2, "long": 1, "long4": 1, "score": 1, "corpus": 2}, by
            assert [r["tokens"] for r in by["pp"]] == [6500, 25600, 51200, 100000] and not any(r["cached"] for r in by["pp"])
            assert all(r["tokens"] == 1501 and r["finish"] == "stop" and 2.9 < r["tokens_per_pass"] <= 3.1 for r in by["c1"]), by["c1"]
            assert all(r["tokens"] == 4 * 1024 for r in by["c4"]), by["c4"]
            assert 90_000 < by["long"][0]["prompt"] < 110_000, by["long"]
            assert 4 * 90_000 < by["long4"][0]["prompt"] < 4 * 110_000 and by["long4"][0]["needles"] == "4/4", by["long4"]
            assert all(len((folder / f"{r['name']}.txt").read_text().split()) == r["tokens"] == 4097 for r in by["corpus"])
            # A server without --dflash takes six rows at most.
            status, points = run("curve", "--rows", "2", "4", "6", out=out)
            assert status == 0 and [r["tokens_per_pass"] > 1.9 for r in points[:-1]] == [True] * 3, points
            assert len(points[-1]["CRUCIBLE_DRAFT_CHAIN"].split(":")) == 17, points
            assert bench.curve({2: 30, 4: 34, 16: 58}) == "curve=0.1:" + ":".join(f"{max(30, 26 + 2 * m) - .1:.1f}" for m in range(1, 17))
            wrong = {"number": "smoke", "color": "smoke", "code": "long", "letter": "score"}
            for change, test in wrong.items():
                script(**{change: "wrong"})
                assert run(test, out=out)[0] == 1, f"bench.py accepted a wrong {change}"
            print(f"PASS bench.py: {len(rows)} results, {len(wrong)} wrong answers found")
        except BaseException:
            print((folder / "log").read_text()[-3000:], file=sys.stderr)
            raise
        finally:
            process.terminate()
            process.wait(60)


if __name__ == "__main__":
    main(*sys.argv[1:])

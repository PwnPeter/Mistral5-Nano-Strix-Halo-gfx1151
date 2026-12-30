#!/usr/bin/env python3
"""Exercise the Linux server parser and the CPU-only batch bridge in a device-free test container."""
import http.client
import os
import pathlib
import subprocess
import sys
import tempfile
import time


def smoke(binary, checkpoint, plugin, drafter):
    assert pathlib.Path("/run/.containerenv").exists()
    with tempfile.TemporaryDirectory() as work:
        link = pathlib.Path(work) / "libcrucible_nemochonk.so"
        link.symlink_to(pathlib.Path(plugin).resolve(strict=True))
        env = dict(os.environ, CRUCIBLE_PLUGIN_DIR=work)
        args = [binary, "serve", checkpoint, "--ctx", "262144", "--vision", "--streams", "1",
                "--no-update-check", "--fit", "off", "--port", "18028", "--allowed-host", "127.0.0.1:18028"]
        for mode, extra in (("MTP", []), ("DFlash", ["--dflash", drafter]),
                            ("DFlash tree", ["--dflash", drafter, "--dflash-tree"])):
            with tempfile.TemporaryFile() as output:
                proc = subprocess.Popen(args + extra, stdout=output, stderr=output, env=env)
                try:
                    for _ in range(300):
                        if proc.poll() is not None:
                            output.seek(0)
                            raise RuntimeError(f"{mode} preflight failed " + output.read().decode(errors="replace")[-800:])
                        client = http.client.HTTPConnection("127.0.0.1", 18028, timeout=1)
                        try:
                            client.request("GET", "/health")
                            if client.getresponse().status == 200:
                                break
                        except OSError:
                            pass
                        finally:
                            client.close()
                        time.sleep(0.1)
                    else:
                        raise TimeoutError(mode)
                    print(f"PASS CPU bridge server preflight {mode}, 262144 context, vision required", flush=True)
                finally:
                    proc.terminate()
                    try:
                        proc.wait(15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


if __name__ == "__main__":
    smoke(*sys.argv[1:])

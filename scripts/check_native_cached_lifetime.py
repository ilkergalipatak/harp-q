#!/usr/bin/env python3
"""Exercise native session ownership with real Python-written v2 files; no GEMV yet."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from check_native_chunks import fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="harpq-cache-lifetime-",
                                     dir=os.environ.get("HARPQ_DIRECT_IO_TEST_DIR")) as directory:
        path = Path(directory) / "valid"
        fixture(path)
        run = subprocess.run([str(args.probe.resolve()), str(path)], capture_output=True,
                             text=True, timeout=60)
        assert run.returncode == 0, (run.stdout, run.stderr)
        print(run.stdout.strip())
        # The session must use the owned reader's mandatory opening SHA checks.
        for label in ("index", "pack"):
            invalid = Path(directory) / label
            fixture(invalid)
            manifest = json.loads((invalid / "manifest.json").read_text())
            name = (manifest["index"]["name"] if label == "index" else
                    next(pack["name"] for pack in manifest["packs"] if pack["size"] > 0))
            with (invalid / name).open("r+b") as stream:
                value = stream.read(1)
                assert len(value) == 1, "corruption fixture must select a nonempty file"
                stream.seek(0)
                stream.write(bytes([value[0] ^ 1]))
            rejected = subprocess.run([str(args.probe.resolve()), str(invalid), "--invalid"],
                                      capture_output=True, text=True, timeout=15)
            assert rejected.returncode == 1 and "SHA-256 mismatch" in rejected.stderr, rejected.stderr
        print("corrupt index/pack rejected before payload allocation")


if __name__ == "__main__":
    main()

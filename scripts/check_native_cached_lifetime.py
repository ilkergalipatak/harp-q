#!/usr/bin/env python3
"""Exercise native session ownership with real Python-written v2 files; no GEMV yet."""
import argparse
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


if __name__ == "__main__":
    main()

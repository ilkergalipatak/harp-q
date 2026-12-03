#!/usr/bin/env bash
set -eCuo pipefail
export PYTHONPATH="$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
sha256sum -c --quiet build-source.sha256
sha256sum run_middle_physical.py serve_middle_bank.py middle_physical_schedule.py launch_middle_request.sh > serve-source.sha256
"$py" -c 'import run_middle_physical; from pathlib import Path; import os; assert (Path(os.environ["DTH"])/"common-seals.json").is_file()'
for arm in split flat; do
    systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u run_middle_physical.py "$arm" > "$arm.log" 2>&1
    sha256sum "live-$arm.json"
done

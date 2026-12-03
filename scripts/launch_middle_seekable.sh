#!/usr/bin/env bash
set -eCuo pipefail
export PYTHONPATH="$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
sha256sum -c --quiet serve-source.sha256
sha256sum MISTRAL_MIDDLE_SEEKABLE.md middle_seekable.py pack_middle_seekable.py run_middle_seekable.py launch_middle_seekable.sh > seek-source.sha256
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u run_middle_seekable.py > seekable.log 2>&1
sha256sum live-seekable.json

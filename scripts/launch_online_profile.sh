#!/usr/bin/env bash
set -eCuo pipefail
export OUT
OUT=$(dirname "$(realpath "$0")")
export PYTHONPATH="$OUT:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
test -s "$OUT/union-report.json"
(cd "$OUT" && sha256sum MISTRAL_GATE_DELIVERY_PROFILE_PROTOCOL.md profile_online_groups.py launch_online_profile.sh > profile-source.sha256)
systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" "$OUT/profile_online_groups.py" > "$OUT/profile.json"
cat "$OUT/profile.json"

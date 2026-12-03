#!/usr/bin/env bash
set -eCuo pipefail
export OUT
OUT=$(dirname "$(realpath "$0")")
prev=$(dirname "$OUT")
export PYTHONPATH="$prev:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
(cd "$prev" && sha256sum -c --quiet source.sha256 && sha256sum -c --quiet host-rans-source.sha256)
ln -s "$prev/quote.json" "$OUT/quote.json"
(cd "$OUT" && sha256sum MISTRAL_ONLINE_LOOKUP_REPLAY_PROTOCOL.md replay_online_lookup.py launch_lookup_replay.sh quote.json > replay-source.sha256)
"$py" "$OUT/replay_online_lookup.py" run
"$py" "$OUT/replay_online_lookup.py" audit > "$OUT/replay-report.json"
"$py" "$OUT/replay_online_lookup.py" audit | cmp - "$OUT/replay-report.json"
cat "$OUT/replay-report.json"

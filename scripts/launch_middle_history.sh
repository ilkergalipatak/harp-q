#!/usr/bin/env bash
set -eCuo pipefail
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
export PYTHONPATH="$PWD:$FROZEN:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export LANG_SOURCE_PIN
LANG_SOURCE_PIN=$(awk '$2=="score_middle_language.py" {print $1}' "$FROZEN/language-source.sha256")
test "${#LANG_SOURCE_PIN}" -eq 64
(cd "$FROZEN" && sha256sum -c --quiet language-source.sha256 && sha256sum -c --quiet source.sha256 && sha256sum -c --quiet support.sha256)
ln -s "$FROZEN/budget.json" budget.json
sha256sum MISTRAL_MIDDLE_HISTORY.md run_middle_history.py middle_history.py launch_middle_history.sh > source.sha256
for arm in lhl hhh lhh hhl; do
    systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u run_middle_history.py "$arm" > "$arm.log" 2>&1
    if test "$arm" = lhl; then cmp language-lhl.npy "$FROZEN/language-dual.npy"; fi
    sha256sum "language-$arm.json"
done

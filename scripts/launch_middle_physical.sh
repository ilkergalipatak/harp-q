#!/usr/bin/env bash
set -eCuo pipefail
export PYTHONPATH="$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
case "$1" in
  build)
    (cd ../.. && sha256sum -c --quiet source.sha256)
    ln -s ../../rans.so rans.so
    sha256sum MISTRAL_MIDDLE_PHYSICAL.md physical_gate_index.py build_middle_physical.py launch_middle_physical.sh > build-source.sha256
    systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u build_middle_physical.py > build.log 2>&1
    sha256sum banks.json ;;
  *) exit 2 ;;
esac

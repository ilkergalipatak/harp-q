#!/usr/bin/env bash
set -eCuo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
test "$CUDA_VISIBLE_DEVICES" = GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8
sha256sum -c --quiet source.sha256
sha256sum -c --quiet support.sha256
sha256sum MISTRAL_MIDDLE_LANGUAGE.md middle_language.py score_middle_language.py launch_middle_language.sh > language-source.sha256
"$py" -c 'from pathlib import Path; import os,score_gguf_control as g;from score_middle_language import old_losses;assert old_losses().shape==(64,9);assert g.sha256_file(Path(g.__file__))=="05f0e1ae6ac44de9da636de1b0b2a0607a71783cabcf2d7e08cc4de8b924c126";assert g.sha256_file(Path(os.environ["L"]))==g.LIB'
for arm in prior split dual; do
    systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u score_middle_language.py "$arm" > "language-$arm.log" 2>&1
    sha256sum "language-$arm.json"
done

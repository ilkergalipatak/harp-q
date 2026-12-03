#!/usr/bin/env bash
set -eCuo pipefail
export POLICY_PIN=e85adf630aa76a772e423bc02dbba47b8fbad004b3d2ea2d4cf0a29dc6aee260
export ERROR_PIN=464f339e92d17ca2550e1a320ac5f807660a8e2405f3ee74be2e17d2340f7167
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
sha256sum -c --quiet source.sha256
sha256sum -c --quiet support.sha256
case "$1" in
    summary)
        "$py" audit_middle_purchase.py > summary.json
        "$py" audit_middle_purchase.py | cmp - summary.json
        cat summary.json
        sha256sum summary.json ;;
    demand)
        sha256sum MISTRAL_MIDDLE_DEMAND.md witness_middle_demand.py middle_demand.py report_middle_purchase.sh > demand-source.sha256
        systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u witness_middle_demand.py run > demand.log 2>&1
        sha256sum demand.json ;;
    audit)
        test "${#DEMAND_PIN}" -eq 64
        sha256sum -c --quiet demand-source.sha256
        "$py" witness_middle_demand.py audit > demand-verified.json
        "$py" witness_middle_demand.py audit | cmp - demand-verified.json
        cat demand-verified.json
        sha256sum demand-verified.json ;;
    *) exit 2 ;;
esac

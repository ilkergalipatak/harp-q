#!/usr/bin/env bash
# One admitted panel, one idle 4090, no network or process eviction.
# Start in the physical bank directory with the archived py, B, P, G, PYTHONPATH.
set -eCuo pipefail
umask 077
w=$(realpath "$1"); draw=$(realpath "$2"); rule=$3; seal=$4
archive=$(realpath ..); root=$(realpath "$draw/../.."); fit="$draw/normalized-input/fit"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$w/code:$draw/normalized-input:$draw:$draw/..:$archive:$archive/..:$PYTHONPATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test -r "$B/base.pack"; test -r "$P/mid.pack"; test -r "$G"
test ! -e "$w/capture"; test ! -e "$w/screen"
cd "$w"
echo "$rule  rule.json" | sha256sum -c -
echo "$seal  panel/seal.json" | sha256sum -c -
"$py" -c 'import sys,json,hashlib,pathlib; r=json.load(open("rule.json"));p=json.load(open("panel/seal.json")); assert p["rule_sha256"]==sys.argv[1] and p["previous_panel"]=="c18190a05f9817fb5f8f0214183fca9a314f212ed141fcb648befc785addcc4b" and p["available_after_previous"]==78 and all(hashlib.sha256((pathlib.Path("code")/k).read_bytes()).hexdigest()==v for k,v in r["code"].items())' "$rule"
# Poll briefly per sample, retaining this real service handle between attempts.
# A changed or broken inventory is not evidence of an idle card.
inventory=/mnt/c/Windows/System32/nvidia-smi.exe
test -x "$inventory"
chosen=
for ((attempt=0; attempt<1440; attempt++)); do
  ids=$(cd / && "$inventory" --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits)
  while read -r id; do
    if "$py" -c 'import sys;from harpq.mixtral_wsl import check_idle;check_idle(sys.argv[1])' "$id"; then
      chosen=$id
      export CUDA_VISIBLE_DEVICES="$id"
      printf 'admitted %s\n' "$id"
      break 2
    fi
  done < <(printf '%s\n' "$ids" | tr -d '\r' | sort -n | awk -F', *' '$3=="NVIDIA GeForce RTX 4090" && $4 ~ /^[0-9]+$/ && $4+0 <= 768 && $5=="0" {print $2}')
  if ((attempt % 30 == 0)); then echo "waiting-for-idle-4090 sample=$attempt"; fi
  sleep 60
done
# No fallback to a pre-existing mask inherited from the launching shell.
test -n "$chosen" || exit 75
id=$chosen
scope=(systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- "$py" -u)
"${scope[@]}" code/capture_protected_panel.py "$root" "$w/capture" --panel "$w/panel" --seal-pin "$seal" --gpu "$id" > capture.log 2>&1
cap=$(sha256sum capture/capture.json | cut -d' ' -f1)
mkdir screen
args=(--archive "$archive" --fit "$fit" --capture "$w/capture" --capture-pin "$cap" --seal "$seal" --gpu "$id" --out "$w/screen")
"${scope[@]}" code/run_protected_screen.py policy "${args[@]}" > screen/policy.log 2>&1
"$py" code/run_reserved_exchange.py "$w" "$fit" buy > buy.sha
buy=$(cat buy.sha); policy=$(sha256sum screen/policy.json | cut -d' ' -f1)
"${scope[@]}" code/run_protected_screen.py error --policy-pin "$policy" "${args[@]}" > screen/error.log 2>&1
"$py" code/run_reserved_exchange.py "$w" "$fit" score --buy-pin "$buy" > decision.sha
cat decision.json

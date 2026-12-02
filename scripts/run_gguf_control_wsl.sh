#!/usr/bin/env bash
# No targets, original BF16 weights, HARP packets or external logits in the scorer.
set -euo pipefail
umask 077
r=$1; d=$2; out=$3; s="$d/src"; py="$r/model-venv/bin/python"
q="$r/anchor-allocate.LRK8uR/llama"; gg="$r/mistral-external-history-v1/private/q4.gguf"
lib="$r/anchor-allocate.LRK8uR/llama-build/bin/libggml-base.so"
ids="$r/mistral-conditional-up-v1/panel/inputs.i64"
case "${4:-graph}" in distill-fit) ids="$d/schur-first.i64";; distill-hold|distill-suffix) ids="$d/schur-last.i64";; distill-*) exit 2;; esac
test "$(git -C "$q" rev-parse HEAD)" = 4762ad7316dcdec20016ab5985fb46a27902204d
test -z "$(git -C "$q" status --porcelain -- gguf-py/gguf)"
mkdir -m700 "$out" "$out/tmp"
export PYTHONPATH="$s/src:$s/scripts:$q/gguf-py" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out/tmp"
export CUDA_VISIBLE_DEVICES=GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8 CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$r/lib:/usr/lib/wsl/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fs=(--ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs "$r" --tmpfs /mnt/c --unshare-net)
files=("$s/src" "$s/scripts" "$q/gguf-py/gguf" "$r/lib" "$r/model-venv" "$lib" "$gg" "$ids" /mnt/c/Windows/System32/nvidia-smi.exe)
args=(scripts/score_gguf_control.py "$ids" "$gg" "$lib" "$out")
if [[ ${4:-graph} == factorial || ${4:-graph} == ffn || ${4:-graph} == distill-* ]];then
  v="$r/mistral-v4-prefix-v1/bank";l="$r/mistral-learned-bands-v1";b="$r/mistral-w2-first-v1"
  a="$r/mistral-w4-activation-v1";crc="$r/e6-clock.lqHZpI/libharpq_clock.so"
  pack="$r/mistral-anchor.XdKuDc/packs";shared="$r/anchor-native.TVRyO7/shared"
  files+=("$crc" "$shared" "$pack/manifest.json" "$pack"/*.self_attn.*.{0,1,2} "$b/bank/manifest.json" "$b/bank"/*.mlp.gate_proj.g0
          "$b/side/manifest.json" "$b/side"/*.mlp.down_proj.top "$a/fit/manifest.json" "$a/fit/diag"/*.mlp.gate_proj.t1
          "$l/fit/manifest.json" "$l/fit"/*.coact "$v")
  args=(scripts/score_gguf_factorial.py "$ids" "$pack" "$shared" "$crc" "$a/fit/manifest.json" "$out" "$b/bank" "$b/side" "$l/fit" "$v" "$gg" "$lib")
  if [[ $4 == ffn ]];then args+=(--ffn);fi
  if [[ $4 == distill-* ]];then
    stage=${4#distill-};args[0]=scripts/score_unpaid_distill.py;args+=("$stage")
    case "$stage" in fit);; hold|suffix)
      src="$d/distill-fit-v1";files+=("$src/result.json" "$src"/L??.fac);args+=(--source "$src" --pin "$5")
      ;;
      *) exit 2;;
    esac
  fi
elif [[ ${4:-graph} != graph ]];then exit 2;fi
for f in "${files[@]}";do
  fs+=(--ro-bind "$f" "$f")
done
fs+=(--bind "$out" "$out" --bind "$HOME/.cache/harpq-gpu-locks" "$HOME/.cache/harpq-gpu-locks")
systemd-run --user --quiet --scope -p MemoryMax=4G -p MemoryHigh=3456M -p MemorySwapMax=0 -- \
  bwrap "${fs[@]}" --chdir "$s" -- "$py" -u "${args[@]}"

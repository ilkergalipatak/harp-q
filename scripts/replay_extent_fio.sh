#!/bin/sh
# Read-only, serial replay of a freshly audited trace; never run against raw devices.
set -eu
trace=$(realpath "$1")
dest=$2
mkdir -m 700 "$dest"
fio --version > "$dest/version"
i=0
for n in 1 4 4 1 1 4 4 1; do
    i=$((i+1))
    fio --readonly --allow_file_create=0 --name=extent --ioengine=io_uring --direct=1 \
        --iodepth=1 --replay_no_stall=1 --read_iolog="$trace/warm-$n.iolog" \
        --output-format=json --output="$dest/$i-$n.json"
done

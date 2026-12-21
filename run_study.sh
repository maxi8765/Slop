#!/usr/bin/env bash
# Run from a clean checkout on local scratch with a persistent results directory.
# This script does not manage the GPU lease. Set an independent stop timer first.
set -euo pipefail
export PYTHONUNBUFFERED=1
dest=${1:?Pass a fresh directory on persistent storage}
mkdir "$dest"
dest=$(realpath "$dest")
out=runs/full
test ! -e "$out"
git rev-parse HEAD > "$dest/revision.txt"
python -m unittest -v
python -m slop fetch
archive_stage() (
    cd "$out"
    shopt -s nullglob
    cp "$dest/revision.txt" .
    tmp=$(mktemp -d)
    python -m zipfile -c "$tmp/$1.zip" *.json *.tsv *.html *.jsonl *.txt
    cp "$tmp/$1.zip" "$dest/$1.zip"
    sync
    cmp "$tmp/$1.zip" "$dest/$1.zip"
    python -m zipfile -t "$dest/$1.zip"
    sha256sum "$dest/$1.zip"
)
for source in LinkedIn Academic; do
    date -u
    python -m slop train --source "$source" --batch-size 5
    archive_stage "$source"
done
for stage in evaluate probe; do
    date -u
    python -m slop "$stage" --batch-size 5
    archive_stage "$stage"
done
date -u
echo COMPLETE

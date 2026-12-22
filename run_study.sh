#!/usr/bin/env bash
# Supply a mounted persistent directory. No lease or judging API is started here.
set -euo pipefail
dest=${1:?Supply a persistent results directory}
mkdir -p "$dest"
dest=$(realpath "$dest")
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
# Pod images may enable hf_transfer, which is not among the pinned packages.
export HF_HUB_ENABLE_HF_TRANSFER=0
opts=()
if [[ ${WIKI:-0} == 1 ]]; then opts+=(--wiki); fi
rev=$(git rev-parse HEAD)
if [[ -e "$dest/revision.txt" ]]; then
  [[ $(cat "$dest/revision.txt") == "$rev" ]] || { echo 'Use a fresh directory for changed code.'; exit 1; }
else
  echo "$rev" > "$dest/revision.txt"
fi
name=${LABEL:-main}
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ && ! "$name" =~ ^(adapters|LinkedIn|Academic)$ ]] || { echo "Invalid LABEL $name."; exit 1; }
[[ ! -e "$dest/$name.zip" ]] || { echo "$dest/$name.zip already exists. Set a new LABEL."; exit 1; }
# Use local scratch for atomic writes, then verify every persistent copy.
work=$(mktemp -d)
echo "Local scratch directory is $work"
backup() {
    local name=$1
    (cd "$work/$name" && python -m zipfile -c "$work/$name.zip" ./*)
    cp "$work/$name.zip" "$dest/$name.zip"
    sync
    cmp "$work/$name.zip" "$dest/$name.zip"
    python -m zipfile -t "$dest/$name.zip"
}
python -m unittest -v
python -m slop fetch "${opts[@]}"
mkdir "$work/adapters"
for source in LinkedIn Academic; do
    if [[ -f "$dest/$source.zip" ]]; then
        python -m zipfile -e "$dest/$source.zip" "$work/$source"
        cmp "$work/$source/revision.txt" "$dest/revision.txt"
        if [[ -e "$work/adapters/fit.json" ]]; then
            cmp "$work/$source/fit.json" "$work/adapters/fit.json"
        fi
        cp "$work/$source/"{fit.json,archive_audit.json,"$source".*} "$work/adapters/"
    fi
    python -m slop train --source "$source" --adapters "$work/adapters" --rank "${RANK:-16}"
    if [[ ! -f "$dest/$source.zip" ]]; then
        mkdir "$work/$source"
        cp "$dest/revision.txt" "$work/adapters/"{fit.json,archive_audit.json,"$source".*} "$work/$source/"
        backup "$source"
    fi
    if [[ ! -f "$dest/$source-peft.zip" ]]; then
        python -m slop export --source "$source" --adapters "$work/adapters" --out "$work/export"
        mv "$work/export/$source" "$work/$source-peft"
        backup "$source-peft"
    fi
done
if [[ -n ${GRID:-} ]]; then
    # Each finished grid point is written straight to the persistent directory,
    # so an interrupted sweep resumes from the next point.
    read -ra grid <<< "$GRID"
    python -m slop sweep --adapters "$work/adapters" --out "$dest/$name" \
        --grid "${grid[@]}" --batch-size "${BATCH:-1}" \
        --max-new-tokens "${LIMIT:-2048}" "${opts[@]}"
    rm -rf -- "$work"
    echo "Saved every grid point in $dest/$name"
    exit 0
fi
python -m slop evaluate --adapters "$work/adapters" --out "$work/$name" \
    --alpha "${ALPHA:-1}" --beta "${BETA:-1}" --max-new-tokens "${LIMIT:-2048}" "${opts[@]}"
cp "$dest/revision.txt" "$work/$name/"
backup "$name"
rm -rf -- "$work"
echo "Saved review and private key in $dest/$name.zip"

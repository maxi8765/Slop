#!/usr/bin/env bash
# Unattended Runpod start command: add each trained adapter at full strength (alpha or beta = -1),
# repeat the original control, and store perplexity and answers in /workspace/plus.
# Must run on an RTX 4090 with the pinned requirements, so the recorded fit settings match.
[[ -x /start.sh ]] && /start.sh &
if [[ ! -e /workspace/plus-finished ]]; then
    export PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=0
    set -o pipefail
    timeout "${MAX_TIME:-3h}" bash -euxo pipefail -c '
        date
        nvidia-smi || true
        [[ -d /root/venv ]] || python3 -m venv /root/venv
        source /root/venv/bin/activate
        rm -rf /root/slop
        git clone -b ldv https://github.com/maxi8765/Slop /root/slop
        cd /root/slop
        python -m pip install -q -r requirements.txt
        python -m unittest
        python -m slop fetch --wiki
        mkdir -p /root/adapters
        for s in LinkedIn Academic; do
            python -m zipfile -e plus/$s.zip /root/unz-$s
            cp /root/unz-$s/{fit.json,archive_audit.json,$s.*} /root/adapters/
        done
        python -m slop sweep --plus --wiki --adapters /root/adapters --out /workspace/plus \
            --batch-size 10 --max-new-tokens 2048
        cd /workspace && python -m zipfile -c slop-plus-results.zip plus plus.log
        date
    ' 2>&1 | tee -a /workspace/plus.log
    status=$?
    echo "Exit status $status" | tee -a /workspace/plus.log
    sync
    if [[ $status -eq 0 ]]; then
        touch /workspace/plus-finished
    else
        sleep 1800
        runpodctl stop pod "$RUNPOD_POD_ID"
    fi
fi
sleep infinity

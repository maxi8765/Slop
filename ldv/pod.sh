#!/usr/bin/env bash
# Unattended Runpod start command for the LDV compression pass.
# Output goes to /workspace/ldv.log and to the container log. On success the Pod stops itself
# (the volume keeps the results); on failure it stays up for 30 minutes for inspection, then stops.
[[ -x /start.sh ]] && /start.sh &
if [[ ! -e /workspace/ldv-finished ]]; then
    export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HOME=/root/hf
    set -o pipefail
    timeout "${MAX_TIME:-3h}" bash -euxo pipefail -c '
        date
        nvidia-smi || true
        [[ -d /root/venv ]] || python3 -m venv /root/venv
        source /root/venv/bin/activate
        rm -rf /root/slop
        git clone -b ldv https://github.com/maxi8765/slop /root/slop
        python -m pip install --upgrade pip
        python -m pip install vllm
        python /root/slop/ldv/rewrite.py /workspace/ldv_rewrites.jsonl
        date
    ' 2>&1 | tee -a /workspace/ldv.log
    status=$?
    echo "Exit status $status" | tee -a /workspace/ldv.log
    sync
    if [[ $status -eq 0 ]]; then
        touch /workspace/ldv-finished
        runpodctl stop pod "$RUNPOD_POD_ID"
    else
        sleep 1800
        runpodctl stop pod "$RUNPOD_POD_ID"
    fi
fi
sleep infinity

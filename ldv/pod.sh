#!/usr/bin/env bash
# Unattended Runpod start command for the LDV compression pass. Saves to /workspace, then stops the Pod.
[[ -x /start.sh ]] && /start.sh &
if [[ ! -e /workspace/ldv-finished ]]; then
    {
        date
        export HF_HUB_ENABLE_HF_TRANSFER=0
        timeout "${MAX_TIME:-3h}" bash -euo pipefail -c '
            [[ -d /root/venv ]] || python3 -m venv /root/venv
            source /root/venv/bin/activate
            rm -rf /root/slop
            git clone -b ldv https://github.com/maxi8765/slop /root/slop
            python -m pip install -q vllm
            python /root/slop/ldv/rewrite.py /workspace/ldv_rewrites.jsonl
        '
        echo "Exit status $?"
        date
    } >> /workspace/ldv.log 2>&1
    touch /workspace/ldv-finished
    sync
    runpodctl stop pod "$RUNPOD_POD_ID" >> /workspace/ldv.log 2>&1
fi
sleep infinity

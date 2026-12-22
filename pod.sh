#!/usr/bin/env bash
# Unattended Runpod start command. Runs the grid, saves to /workspace, then stops the Pod.
# Restarting the Pod after completion only brings up its normal services for downloads.
dest=/workspace/slop-qlora
[[ -x /start.sh ]] && /start.sh &
if [[ ! -e /workspace/finished ]]; then
    {
        date
        rm -rf /root/slop
        timeout "${MAX_TIME:-6h}" bash -euo pipefail -c '
            [[ -d /root/venv ]] || python3 -m venv /root/venv
            source /root/venv/bin/activate
            git clone https://github.com/maxi8765/slop /root/slop
            cd /root/slop
            python -m pip install -q -r requirements.txt
            GRID=${GRID:-"0.2 0.5 0.8 1"} BATCH=${BATCH:-10} WIKI=1 LABEL=grid bash run_study.sh "$1"
        ' _ "$dest"
        echo "Exit status $?"
        date
    } >> /workspace/run.log 2>&1
    touch /workspace/finished
    sync
    runpodctl stop pod "$RUNPOD_POD_ID" >> /workspace/run.log 2>&1
fi
sleep infinity

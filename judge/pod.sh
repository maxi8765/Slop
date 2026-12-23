#!/usr/bin/env bash
# Unattended Runpod start command for the blinded judge pass. Results go to /workspace.
# On success the Pod stops itself (the volume keeps the results); on failure it stays up 30 minutes, then stops.
[[ -x /start.sh ]] && /start.sh &
if [[ ! -e /workspace/judge-finished ]]; then
    export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HOME=/root/hf
    set -o pipefail
    timeout "${MAX_TIME:-4h}" bash -euxo pipefail -c '
        date
        nvidia-smi || true
        [[ -d /root/venv ]] || python3 -m venv /root/venv
        source /root/venv/bin/activate
        rm -rf /root/slop
        git clone -b ldv https://github.com/maxi8765/Slop /root/slop
        python -m pip install --upgrade pip
        python -m pip install vllm
        python /root/slop/judge/judge.py RedHatAI/gemma-3-27b-it-quantized.w4a16 /workspace/judge_gemma.jsonl
        rm -rf /root/hf/hub/models--RedHatAI--gemma-3-27b-it-quantized.w4a16
        python /root/slop/judge/judge.py casperhansen/llama-3.3-70b-instruct-awq /workspace/judge_llama.jsonl
        date
    ' 2>&1 | tee -a /workspace/judge.log
    status=$?
    echo "Exit status $status" | tee -a /workspace/judge.log
    sync
    if [[ $status -eq 0 ]]; then
        touch /workspace/judge-finished
        runpodctl stop pod "$RUNPOD_POD_ID"
    else
        sleep 1800
        runpodctl stop pod "$RUNPOD_POD_ID"
    fi
fi
sleep infinity

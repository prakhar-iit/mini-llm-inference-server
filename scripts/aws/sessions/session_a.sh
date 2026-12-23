#!/usr/bin/env bash
# Drives session A from the laptop. Nothing here launches or starts an instance.
#
#   session_a.sh push   <ip>   copy this checkout (with tags) to the instance
#   session_a.sh login  <ip>   Hugging Face login on the instance; you type the token there
#   session_a.sh start  <ip>   start smoke_a.sh in tmux; needs MODEL=<Hugging Face id>, and takes FRESH=1 to measure again
#   session_a.sh status <ip>   summary so far and GPU use
#   session_a.sh fetch  <ip>   copy results/ back into results/session_a/ (or DEST=...)
set -euo pipefail
cd "$(dirname "$0")/../../.."
cmd=${1:?push|login|start|status|fetch} ip=${2:?instance public IP}
KEY=${KEY:-$HOME/.ssh/aws-gpu-machine-cred.pem}
SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=15)
R=minillm
case $cmd in
  push)
    rsync -az --delete -e "${SSH[*]}" --exclude models --exclude results --exclude '.venv*' --exclude __pycache__ \
      --exclude '*.egg-info' --exclude .DS_Store --exclude .env --exclude .claude --exclude .git/worktrees ./ "ubuntu@$ip:$R/" ;;
  login)
    "${SSH[@]}" -t "ubuntu@$ip" "export PATH=\$HOME/.local/bin:\$PATH; command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; uvx --from huggingface_hub hf auth login" ;;
  start)
    : "${MODEL:?say which model, such as MODEL=meta-llama/Llama-3.2-3B}"
    "${SSH[@]}" "ubuntu@$ip" "cd $R && mkdir -p results/smoke_a && tmux new-session -d -s smoke 'MODEL=$MODEL FRESH=${FRESH:-} bash scripts/aws/sessions/smoke_a.sh 2>&1 | tee -a results/smoke_a/console.log'" ;;
  status)
    "${SSH[@]}" "ubuntu@$ip" "cd $R && tail -n 60 results/smoke_a/*/summary.txt; tail -n 5 results/smoke_a/console.log; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader" ;;
  fetch)
    DEST=${DEST:-results/session_a}; mkdir -p "$DEST"
    rsync -az -e "${SSH[*]}" "ubuntu@$ip:$R/results/" "$DEST/" ;;
  *) echo "unknown command: $cmd" >&2; exit 2 ;;
esac

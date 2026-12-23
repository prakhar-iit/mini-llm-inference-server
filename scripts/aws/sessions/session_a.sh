#!/usr/bin/env bash
# Drives a session from the laptop: RUN=smoke_a (one L4, the default) or RUN=n1_a (N1 session A, four L4s). Nothing here launches or starts an instance.
#
#   session_a.sh push   <ip>   copy this checkout (with tags) to the instance
#   session_a.sh login  <ip>   Hugging Face login on the instance; you type the token there
#   session_a.sh start  <ip>   start $RUN.sh in tmux; needs MODEL=<Hugging Face id> (smoke_a only), S3_RESULTS=s3://<bucket>/<run name>;
#                              FRESH=1 measures again
#   session_a.sh status <ip>   summary so far and GPU use
#   session_a.sh fetch  <ip>   copy results/ back into results/session_a/ (or DEST=...); only needed if the S3 upload failed
set -euo pipefail
cd "$(dirname "$0")/../../.."
cmd=${1:?push|login|start|status|fetch} ip=${2:?instance public IP}
KEY=${KEY:-$HOME/.ssh/aws-gpu-machine-cred.pem}
SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=15)
R=minillm
RUN=${RUN:-smoke_a}
case $cmd in
  push)
    rsync -az --delete -e "${SSH[*]}" --exclude models --exclude results --exclude '.venv*' --exclude __pycache__ \
      --exclude '*.egg-info' --exclude .DS_Store --exclude .env --exclude .claude --exclude .git/worktrees ./ "ubuntu@$ip:$R/" ;;
  login)
    "${SSH[@]}" -t "ubuntu@$ip" "export PATH=\$HOME/.local/bin:\$PATH; command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; uvx --from huggingface_hub hf auth login" ;;
  start)
    [[ $RUN != smoke_a ]] || : "${MODEL:?say which model, such as MODEL=meta-llama/Llama-3.2-3B}"
    : "${S3_RESULTS:?where results go, such as S3_RESULTS=s3://<bucket>/3b-2026-12-23}"
    "${SSH[@]}" "ubuntu@$ip" "cd $R && mkdir -p results/$RUN && tmux new-session -d -s $RUN '${MODEL:+MODEL=$MODEL }FRESH=${FRESH:-} S3_RESULTS=$S3_RESULTS bash scripts/aws/sessions/$RUN.sh 2>&1 | tee -a results/$RUN/console.log'" ;;
  status)
    "${SSH[@]}" "ubuntu@$ip" "cd $R && tail -n 60 results/$RUN/*/summary.txt; tail -n 5 results/$RUN/console.log; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader" ;;
  fetch)
    DEST=${DEST:-results/session_a}; mkdir -p "$DEST"
    rsync -az -e "${SSH[*]}" "ubuntu@$ip:$R/results/" "$DEST/" ;;
  *) echo "unknown command: $cmd" >&2; exit 2 ;;
esac

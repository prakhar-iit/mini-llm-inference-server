#!/usr/bin/env bash
# N1, session A: one g6.12xlarge (4x L4). Runs ON the instance, from the repo root. Plan: docs/studies/N1-*.md.
#
#   S3_RESULTS=s3://<bucket>/<run name> bash scripts/aws/sessions/n1_a.sh
#   DRY_RUN=1 bash scripts/aws/sessions/n1_a.sh   # only print the steps
#
# In order: setup; every script once at a tiny size; correctness on real GPUs; then the timings. If our engine's split
# model fails its checks, its timings are skipped and vLLM's still run. The instance stops at the end, and after
# MAX_MINUTES in any case. A rerun skips the steps that passed. Other settings: common.sh.
# Before starting: `hf auth login` on the instance, with access to Llama-3.1-8B and Llama-3.3-70B-Instruct granted.
set -uo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1 PATH="$PWD/.venv/bin:$HOME/.local/bin:$PATH" HF_HUB_DISABLE_TELEMETRY=1 MPLBACKEND=Agg
MAX_MINUTES=${MAX_MINUTES:-240}
OUT=results/n1_a/run
D=results/n1_a
B8=meta-llama/Llama-3.1-8B
B70=RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic  # 8-bit weights, made for vLLM
M8=models/${B8##*/} M70=models/${B70##*/}
export MINILLM_MODEL_DIR="$PWD/$M8"  # the slow tests' model
PY=.venv/bin/python
mkdir -p "$OUT"
. scripts/aws/sessions/common.sh
GPU_LOG=index,$GPU_LOG  # four GPUs: each line says which
begin

# --- setup ----------------------------------------------------------------------------------------------------
step machine 1m "nvidia-smi; nvidia-smi topo -m; lscpu; free -g; df -h; test \$(nvidia-smi -L | wc -l) -eq 4" || exit 1
# The models (90 GB) go on one of the instance's own fast disks. It is empty again after every stop of the instance.
cat >"$OUT/disk.sh" <<'EOS'
set -e
dir=/opt/dlami/nvme  # where AWS's deep learning image mounts these disks
if ! mountpoint -q $dir; then
  dir=/mnt/local
  if ! mountpoint -q $dir; then
    dev=$(lsblk -dno NAME,MODEL | awk '/Instance Storage/ {print "/dev/" $1; exit}')
    test -n "$dev"
    if sudo blkid "$dev" || lsblk -no MOUNTPOINT "$dev" | grep -q .; then echo "$dev is already in use"; exit 1; fi
    sudo mkfs.ext4 -q "$dev"
    sudo mkdir -p $dir
    sudo mount "$dev" $dir
  fi
fi
sudo mkdir -p $dir/models
sudo chown "$(id -un)" $dir/models
if [[ -L models ]]; then rm models; elif [[ -d models ]]; then rmdir models; fi
ln -s $dir/models models
df -h $dir
EOS
rm -f "$OUT/disk.ok" "$OUT/model_8b.ok" "$OUT/model_70b.ok"  # after a stop the disk is empty; downloads resume by themselves
step disk 5m "bash $OUT/disk.sh" || exit 1
step uv 5m "command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh" || exit 1
step venv 20m "uv venv --clear --python 3.12 .venv && uv pip install --python $PY -e '.[dev,cuda]'" || exit 1
step cuda 2m "$PY -c 'import torch; assert torch.cuda.device_count() == 4; print(torch.__version__, torch.version.cuda)'" || exit 1
step hf_login 1m ".venv/bin/hf auth whoami" || { echo "Log in first: .venv/bin/hf auth login"; exit 1; }
step model_8b 60m "$PY scripts/download_model.py $B8" || exit 1
# vLLM in its own environment: its PyTorch version may not suit FlashInfer
VLLM=
step venv_vllm 40m "uv venv --clear --python 3.12 .venv-vllm && uv pip install --python .venv-vllm/bin/python 'vllm>=0.35' && .venv-vllm/bin/vllm --version" && VLLM=1
FP8=
[[ -n $VLLM ]] && step model_70b 90m "$PY scripts/download_model.py $B70" && FP8=1

# --- every script once, tiny: a broken one shows up in minutes ------------------------------------------------
L="$PY benchmarks/n1_layouts.py"
W=check,compare,fixed,prefill
step quick_allreduce 5m "$PY benchmarks/allreduce.py --gpus 2 --reps 5 --out $OUT/quick_allreduce.csv" || exit 1
step quick_ours 15m "$L --name ours-tp2 --engine ours --tp 2 --model-dir $M8 --scale 0.05 --out-dir $OUT/quick --workloads $W" || exit 1
[[ -n $VLLM ]] && { step quick_vllm 20m "$L --name vllm-tp2 --engine vllm --tp 2 --model-dir $M8 --scale 0.05 --out-dir $OUT/quick --workloads $W,gsm8k" || VLLM= FP8=; }

# --- correctness on real GPUs ---------------------------------------------------------------------------------
OURS=1
step tests_tp 45m "$PY -m pytest -q -rs -s -m 'slow or not slow' tests/test_tensor_parallel.py | tee -a /dev/stderr | grep -E '[0-9]+ passed' | grep -vqE 'skipped|failed'" || OURS=
for n in 1 2 4; do
  step check_tp$n 15m "$L --name ours-tp$n --engine ours --tp $n --model-dir $M8 --workloads check --out-dir $D/check" || OURS=
done
step check_answers 15m "$PY benchmarks/n1_check.py answers $D/check --reference ours-tp1 --layouts ours-tp2,ours-tp4 --model-dir $M8" || OURS=
[[ -n $OURS ]] || echo "OUR ENGINE'S TIMINGS ARE SKIPPED: a correctness check failed" | tee -a "$OUT/summary.txt"

# --- timings --------------------------------------------------------------------------------------------------
step allreduce_8b 10m "$PY benchmarks/allreduce.py --gpus 2,4 --hidden 4096 --layers 32 --out $D/allreduce_8b.csv"
step allreduce_70b 10m "$PY benchmarks/allreduce.py --gpus 4 --hidden 8192 --layers 80 --out $D/allreduce_70b.csv"
EXPECT=
for n in 1 2 4; do  # A1, A2: both engines
  [[ -n $OURS ]] && { step ours_tp$n 30m "$L --name ours-tp$n --engine ours --tp $n --model-dir $M8 --workloads $W --out-dir $D"; EXPECT+=" ours-tp$n:$W"; }
  [[ -n $VLLM ]] && { step vllm_tp$n 30m "$L --name vllm-tp$n --engine vllm --tp $n --model-dir $M8 --workloads $W --out-dir $D"; EXPECT+=" vllm-tp$n:$W"; }
done
if [[ -n $VLLM ]]; then
  step vllm_pp4 30m "$L --name vllm-pp4 --engine vllm --pp 4 --model-dir $M8 --workloads $W --out-dir $D"  # A3
  EXPECT+=" vllm-pp4:$W"
  # vLLM's splits against vLLM on one GPU. Informational: its timings are reported either way.
  step vllm_answers 15m "$PY benchmarks/n1_check.py answers $D --reference vllm-tp1 --layouts vllm-tp2,vllm-tp4,vllm-pp4 --model-dir $M8"
fi
if [[ -n $FP8 ]]; then  # A4
  step vllm_70b 45m "$L --name vllm-70b-fp8-tp4 --engine vllm --tp 4 --model-dir $M70 --workloads $W,gsm8k --out-dir $D --start-timeout 1500"
  EXPECT+=" vllm-70b-fp8-tp4:$W,gsm8k"
fi
# Fails if anything planned is missing, engines that were skipped included: read its log before the instance stops.
step complete 1m "test -n '$OURS' -a -n '$VLLM' -a -n '$FP8' && $PY benchmarks/n1_check.py files $D --expect $EXPECT"

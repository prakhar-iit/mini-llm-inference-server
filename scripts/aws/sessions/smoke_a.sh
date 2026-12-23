#!/usr/bin/env bash
# Session A: the smoke run on a g6.xlarge (scripts/aws/sessions/v1.md). Runs ON the instance, from the repo root.
#
#   bash scripts/aws/sessions/smoke_a.sh          # every step, then stop the instance
#   KEEP_UP=1 bash scripts/aws/sessions/smoke_a.sh  # don't stop it at the end
#   DRY_RUN=1 bash scripts/aws/sessions/smoke_a.sh  # only print the steps
#   MODEL=meta-llama/Llama-3.2-3B bash ...          # another model (default: the 8B), with its own logs and markers
#
#   FRESH=1 bash ...                              # measure again: old results move to results/old-<time>; setup is kept
#   S3_RESULTS=s3://<bucket>/<run name> bash ...  # upload results/ there after every step, and as results.tar.gz at the end
#
# A failed step is recorded and the run continues. A rerun skips the steps that passed.
# Logs: results/smoke_a/<model>/<step>.log. Summary: summary.txt next to them.
set -uo pipefail
cd "$(dirname "$0")/../../.."
# .venv/bin: FlashInfer runs `ninja` from PATH to compile its kernels.
export PYTHONUNBUFFERED=1  # so each log shows progress while its step runs
export PATH="$PWD/.venv/bin:$HOME/.local/bin:$PATH" HF_HUB_DISABLE_TELEMETRY=1 MPLBACKEND=Agg
MODEL=${MODEL:-meta-llama/Llama-3.1-8B}
NAME=${MODEL##*/}
OUT=results/smoke_a/$NAME
M=models/$NAME
export MINILLM_MODEL_DIR="$PWD/$M"  # the slow tests' model
PY=.venv/bin/python
PYFA=.venv-flashattn/bin/python
if [[ -n "${FRESH:-}" && -z "${DRY_RUN:-}" ]]; then
  old=results/old-$(date -u +%Y%m%d-%H%M%S)
  mkdir -p "$old" "$OUT"
  find results -maxdepth 1 -type f ! -name console.log -exec mv -t "$old" {} +
  mkdir -p "$old/run"
  find "$OUT" -maxdepth 1 -type f \( -name 's[0-6]*' -o -name 'ladder*' -o -name 'crosscheck*' -o -name 'gpu_use*' -o -name 'complete*' \
    -o -name 'check*' -o -name 'g2_*' -o -name 'worktrees*' -o -name 'machine*' -o -name 'summary.txt' -o -name 'finished' \) -exec mv -t "$old/run" {} +
fi
mkdir -p "$OUT"

# Once per second, for the report: GPU busy %, memory-controller busy %, memory (MiB), power (W), clock (MHz), temperature (°C)
# and why the clock is lowered (0x4 = power limit, 0x20 and 0x40 = heat). gpu_use.py reads them in this order.
GPU_LOG=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu,clocks_event_reasons.active

upload() {  # copy results/ to S3; on failure the files are still on the disk and the run goes on
  [[ -n "${S3_READY:-}" ]] || return 0
  timeout 5m aws s3 sync results/ "$S3_RESULTS/results/" --exclude 'old-*' --only-show-errors \
    || { echo "WARNING: upload to S3 failed; the results are still on this disk" | tee -a "$OUT/summary.txt"; return 1; }
}

step() {  # step <name> <timeout> <command string>
  local name=$1 limit=$2 cmd=$3 t0=$SECONDS rc
  if [[ -n "${DRY_RUN:-}" ]]; then printf '%-16s %-5s %s\n' "$name" "$limit" "$cmd"; return 0; fi
  if [[ -f "$OUT/$name.ok" ]]; then echo "== $name: passed earlier, skipped"; return 0; fi
  echo "== $name: started $(date +%H:%M:%S)"
  : >"$OUT/$name.log"
  nvidia-smi --query-gpu=$GPU_LOG --format=csv,noheader,nounits -lms 1000 >"$OUT/$name.gpu.csv" 2>/dev/null &
  local loggers=$!
  if [[ -f "$OUT/dcgm.ok" ]]; then  # hardware counters: compute units, matrix units, memory interface active
    dcgmi dmon -e 1002,1004,1005 -d 1000 >"$OUT/$name.dcgm.txt" 2>/dev/null &
    loggers+=" $!"
  fi
  timeout --kill-after=30 "$limit" bash -o pipefail -c "$cmd" >>"$OUT/$name.log" 2>&1
  rc=$?
  kill $loggers 2>/dev/null; wait $loggers 2>/dev/null
  if [[ $rc -eq 0 ]]; then
    touch "$OUT/$name.ok"; echo "PASS $name $((SECONDS - t0))s" | tee -a "$OUT/summary.txt"
  else
    echo "FAIL $name rc=$rc $((SECONDS - t0))s (124 = timeout)" | tee -a "$OUT/summary.txt"
    tail -n 15 "$OUT/$name.log"
  fi
  upload
  return $rc
}

finish() {
  [[ -n "${DRY_RUN:-}" ]] && return
  echo "run finished $(date -u +%FT%TZ)" | tee -a "$OUT/summary.txt"
  touch "$OUT/finished"
  if [[ -n "${S3_READY:-}" ]]; then  # one file as well, so one link is enough to download the run
    # tar returns 1 when a log grows while it reads it: harmless
    upload && { tar czf /tmp/results.tar.gz --exclude='results/old-*' results; [[ $? -le 1 ]]; } \
      && timeout 10m aws s3 cp /tmp/results.tar.gz "$S3_RESULTS/results.tar.gz" --only-show-errors \
      && echo "UPLOADED $S3_RESULTS/results.tar.gz" || echo "UPLOAD FAILED: the results are only on this disk"
  fi
  if [[ -z "${KEEP_UP:-}" ]]; then
    sudo shutdown -c 2>/dev/null; sudo shutdown -h +15 "session A finished"
    echo "Instance stops in 15 minutes (cancel: sudo shutdown -c)."
  fi
}
trap finish EXIT
if [[ -z "${DRY_RUN:-}" ]]; then
  rm -f "$OUT/finished"
  echo "run started $(date -u +%FT%TZ) $(git rev-parse --short HEAD)" >>"$OUT/summary.txt"
  if [[ -n "${S3_RESULTS:-}" ]]; then  # find out now, not after hours, that the upload can't work
    S3_RESULTS=${S3_RESULTS%/}
    if [[ -n "${FRESH:-}" && -n "$(aws s3 ls "$S3_RESULTS/" 2>/dev/null)" ]]; then
      echo "$S3_RESULTS already holds a run: pick a new name"; exit 1
    fi
    echo "started $(date -u +%FT%TZ)" | aws s3 cp - "$S3_RESULTS/started.txt" || { echo "Can't write to $S3_RESULTS"; exit 1; }
    S3_READY=1
  fi
fi

# with_server <port> <server env> <server flags> <client command> <study> <engine tag> <run tag>: check the engine's version, start a server, wait for it, run, stop it.
cat >"$OUT/with_server.sh" <<'EOS'
port=$1 envs=$2 flags=$3 client=$4 study=$5 tag=$6 run=$7
# Stop here if this environment would serve another version of the engine
env $envs .venv/bin/python benchmarks/engine_check.py "$study" "$tag" --tag "$run" || exit 1
env $envs .venv/bin/python -m minillm.server --model-dir "$MINILLM_MODEL_DIR" --port "$port" $flags &
pid=$!
trap 'kill $pid 2>/dev/null; wait $pid 2>/dev/null' EXIT
for _ in $(seq 300); do
  curl -sf "http://127.0.0.1:$port/health" >/dev/null && { eval "$client"; exit $?; }
  kill -0 $pid 2>/dev/null || { echo "server exited during startup"; exit 1; }
  sleep 2
done
echo "server not ready after 600 s"; exit 1
EOS
WS="bash $OUT/with_server.sh"

# --- A1 setup -------------------------------------------------------------------------------------------------
step machine 1m "nvidia-smi; lscpu; free -g; df -h; nvidia-smi --query-gpu=$GPU_LOG,power.limit,clocks.max.sm --format=csv" || exit 1
# 16 GB of RAM is the same size as the 8B, so Hugging Face's CPU load needs swap.
step swap 5m "swapon --show | grep -q swapfile || { sudo fallocate -l 24G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile; }"
# NVIDIA DCGM, for hardware counters. Optional: without it the report shows calculated shares only.
cat >"$OUT/dcgm_setup.sh" <<'EOS'
set -e
if ! command -v dcgmi >/dev/null; then
  cuda=$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+')
  sudo apt-get update -qq
  sudo apt-get install -y -qq --install-recommends "datacenter-gpu-manager-4-cuda$cuda"
fi
pgrep -x nv-hostengine >/dev/null || sudo systemctl start nvidia-dcgm || sudo nv-hostengine
sleep 3
dcgmi profile --list --entity-id gpu:0
timeout 20 dcgmi dmon -e 1002,1004,1005 -d 1000 -c 3 | tee /dev/stderr | grep -qE '^GPU.*[0-9]\.[0-9]'  # real numbers, not N/A
EOS
step dcgm 10m "bash $OUT/dcgm_setup.sh"
step uv 5m "command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh" || exit 1
step venv 20m "uv venv --clear --python 3.12 .venv && uv pip install --python $PY -e '.[dev,cuda]'" || exit 1
step cuda 2m "$PY -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'" || exit 1
step hf_login 1m ".venv/bin/hf auth whoami" || { echo "Log in first: .venv/bin/hf auth login"; exit 1; }
step model 60m "$PY scripts/download_model.py $MODEL" || exit 1

# --- A2, A3 tests ---------------------------------------------------------------------------------------------
step tests_fast 20m "$PY -m pytest -q -rs"
step tests_slow 90m "$PY -m pytest -q -rs -s -m slow"

# --- A4 flash-attn, in its own environment (decision 7) -------------------------------------------------------
if step venv_fa 40m "uv venv --clear --python 3.12 .venv-flashattn && uv pip install --python $PYFA -e '.[dev,flashattn]'"; then
  # -k flash_attn, and a skip counts as a failure: it would mean the library didn't load.
  step kernels_fa 30m "$PYFA -m pytest -q -rs -s -m 'slow or not slow' -k flash_attn tests/test_kernels.py | tee -a /dev/stderr | grep -E '[0-9]+ passed' | grep -vq skipped"
fi
step kernels_fi 30m "$PY -m pytest -q -rs -s -m 'slow or not slow' -k flashinfer tests/test_kernels.py | tee -a /dev/stderr | grep -E '[0-9]+ passed' | grep -vq skipped"

# --- A5 every study's smoke command ---------------------------------------------------------------------------
# Request-based studies send 200 requests (S6: 20 at each of 5 shared fractions, cache off and on = 200), fixed by
# the seed, so every engine and every rerun gets the same ones.
# Every study runs its milestone's own code from a worktree at that tag, and stops if it would run any other
# (benchmarks/engine_check.py); the versions used go to results/engines_<tag>.csv.
step worktrees 1m "for t in m0 m1 m2 m3 m4 m5 m6; do test -d ../minillm-\$t || git worktree add ../minillm-\$t \$t || exit 1; done"
# Every study script once at a tiny size, then a check that it recorded everything: a broken script stops the run here,
# after minutes, not after an hour.
C="--model-dir $M --tag check-$NAME"
C5="$C --kv-gb 0.5 --max-model-len 512 --requests 6 --out-max 24 --batches 1 --contexts 128 --decode-steps 6"
step check_s3 5m "PYTHONPATH=../minillm-m3/src $PY benchmarks/s3_batch_sweep.py $C --gpu l4 --batches 1,2 --decode-steps 6 --prefill-reps 2 --mixed-requests 4 --mixed-batch 2 --mixed-max 24" || exit 1
step check_s5_m4 5m "PYTHONPATH=../minillm-m4/src $PY benchmarks/s5_kv_pressure.py $C5 --layout contiguous" || exit 1
step check_s5 5m "PYTHONPATH=../minillm-m5/src $PY benchmarks/s5_kv_pressure.py $C5 --fractions 1,0.5 --backends torch_ref" || exit 1
step check_s6 5m "PYTHONPATH=../minillm-m6/src $PY benchmarks/s6_shared_prefixes.py $C --prompt-len 128 --fractions 0.5 --requests 3 --sessions 2 --agent-scale 0.1 --kv-gb 0.5" || exit 1
step check_ladder 15m "$PY benchmarks/ladder.py $C --prompt-len 128 --requests 3 --out-min 4 --out-max 4" || exit 1
step check_g2 10m "PYTHONPATH=../minillm-m6/src $PY benchmarks/g2_quality.py --model-dir $M --engine final --gsm8k 3 --max-new-tokens 8 --out $OUT/check_g2.json" || exit 1
step check_files 1m "$PY benchmarks/complete.py --tag check-$NAME --only s3,s5,s6,ladder" || exit 1
# 646 tokens = the average text length while M0 generates in the M0–M6 test; 617 = its average prompt. crosscheck.py
# compares the two tests there.
step s0_tiny 10m "PYTHONPATH=../minillm-m0/src $PY benchmarks/s0_no_cache.py --tiny --tag smoke-$NAME-tiny"
step s0 15m "PYTHONPATH=../minillm-m0/src $PY benchmarks/s0_no_cache.py --model-dir $M --lengths 128,256,512,617,646,1024,2048,4096 --reps 20 --gen-tokens 32 --tag smoke-$NAME"
step s1 15m "PYTHONPATH=../minillm-m1/src $PY benchmarks/s1_prefill_decode.py --model-dir $M --gpu l4 --prompt-lengths 128,256,512,617,646,1024,2048,4096 --prefill-reps 20 --decode-tokens 300 --tag smoke-$NAME"
# One long decode, to compare the calculated memory bandwidth with DCGM's
[[ -n "${DRY_RUN:-}" || -f $OUT/dcgm.ok ]] && step s1_check 10m "PYTHONPATH=../minillm-m1/src $PY benchmarks/s1_prefill_decode.py --model-dir $M --gpu l4 --prompt-lengths 128 --prefill-reps 1 --decode-tokens 1500 --tag smoke-$NAME-check"
step s2 30m "rm -f $OUT/s2_steps.jsonl $OUT/s2_timeline.jsonl; $WS 8000 PYTHONPATH=../minillm-m2/src '--max-model-len 2048 --step-log $OUT/s2_steps.jsonl --timeline-log $OUT/s2_timeline.jsonl' '$PY benchmarks/s2_overhead_queueing.py --base-url http://127.0.0.1:8000 --vocab-size 128256 --overhead-n 20 --service-n 20 --per-rate 200 --warmup 0 --output-len 8 --rhos 0.3,0.6,0.9 --tag smoke-$NAME && sleep 2' S2 m2 smoke-$NAME"
step s3 30m "PYTHONPATH=../minillm-m3/src $PY benchmarks/s3_batch_sweep.py --model-dir $M --gpu l4 --batches 1,2,4,8,16 --decode-steps 32 --mixed-requests 200 --tag smoke-$NAME"
# The real S4 data (arXiv papers, UltraChat prompts) at its real prompt length, so a broken download shows up here.
step s4_data 20m "$WS 8000 PYTHONPATH=../minillm-m4/src '--max-model-len 8192 --max-batch-size 2' '$PY benchmarks/s4_mixed_traffic.py --base-url http://127.0.0.1:8000 --tokenizer $M --a-shape 8000,16 --b-shape 64,32 --rates 0.5 --per-rate 20 --warmup 0 --tag smoke-$NAME-data' S4 m4 smoke-$NAME-data"
# The same 200 real requests (fixed by the seed, prompts and arrival times included) to M3 and to M4.
S4="--tokenizer $M --a-shape 2000,50 --b-shape 64,128 --rates 1 --per-rate 200 --warmup 0"
# The server writes its step log when idle and appends, so: a fresh file, and a pause before the server is stopped.
step s4_m3 20m "rm -f $OUT/s4_m3_steps.jsonl; $WS 8001 PYTHONPATH=../minillm-m3/src '--max-model-len 2560 --max-batch-size 4 --step-log $OUT/s4_m3_steps.jsonl' '$PY benchmarks/s4_mixed_traffic.py --base-url http://127.0.0.1:8001 $S4 --tag smoke-$NAME-m3 && sleep 2' S4 m3 smoke-$NAME"
step s4_m4 20m "rm -f $OUT/s4_m4_steps.jsonl; $WS 8000 PYTHONPATH=../minillm-m4/src '--max-model-len 2560 --max-batch-size 4 --step-log $OUT/s4_m4_steps.jsonl' '$PY benchmarks/s4_mixed_traffic.py --base-url http://127.0.0.1:8000 $S4 --tag smoke-$NAME-m4 && sleep 2' S4 m4 smoke-$NAME"
step s4_compare 5m "$PY benchmarks/s4_mixed_traffic.py --compare smoke-$NAME-m3,smoke-$NAME-m4"
S5="--model-dir $M --kv-gb 1 --max-model-len 2048 --requests 200 --out-max 256 --batches 1,8 --contexts 256,1024"
step s5_m4 20m "PYTHONPATH=../minillm-m4/src $PY benchmarks/s5_kv_pressure.py $S5 --layout contiguous --tag smoke-$NAME"
step s5 45m "PYTHONPATH=../minillm-m5/src $PY benchmarks/s5_kv_pressure.py $S5 --fractions 1,0.5,0.25,0.125 --backends torch_ref,flashinfer --tag smoke-$NAME"
[[ -n "${DRY_RUN:-}" || -f $OUT/venv_fa.ok ]] && step s5_fa 20m "PYTHONPATH=../minillm-m5/src $PYFA benchmarks/s5_kv_pressure.py $S5 --skip a,b,m4 --backends torch_ref,flash_attn --tag smoke-$NAME-fa"
step s6 30m "PYTHONPATH=../minillm-m6/src $PY benchmarks/s6_shared_prefixes.py --model-dir $M --prompt-len 1024 --requests 20 --sessions 24 --agent-scale 0.2 --kv-gb 0.5 --tag smoke-$NAME"

# The same 100 real requests through every engine, m0 to m6 (each from its tag).
step ladder 60m "$PY benchmarks/ladder.py --model-dir $M --tag smoke-$NAME"
# Every engine at four text lengths: time per request, compute, bandwidth, KV and peak memory in each phase.
LENGTHS="128 512 1024 1984"  # 1,984 + 32 new tokens fits the engines' 2,048-token limit
for n in $LENGTHS; do
  step ladder_len$n 25m "$PY benchmarks/ladder.py --model-dir $M --prompt-len $n --requests 16 --out-min 32 --out-max 32 --tag smoke-$NAME-len$n"
done
# Shares of the GPU's peak for every study, and one file with every request's time, tokens, operations and KV
step gpu_use 2m "$PY benchmarks/gpu_use.py --results results --tag smoke-$NAME --model $NAME --gpu l4"
# Fails if anything promised is missing: read its log before stopping the instance.
step complete 1m "$PY benchmarks/complete.py --tag smoke-$NAME --run $OUT --lengths ${LENGTHS// /,}"
# Fails if two studies disagree by more than 5% on a number they share: look at the difference before reporting.
step crosscheck 2m "$PY benchmarks/crosscheck.py --tag smoke-$NAME"

# --- A6 G2 on 100 questions ---------------------------------------------------------------------------------
step g2_hf 30m "$PY benchmarks/g2_quality.py --model-dir $M --engine hf --ppl-tokens 4096 --gsm8k 100"
# Both fail if they are worse than Hugging Face in this run. ours = one question at a time (the model's math); final = the
# engine the report's headline is about: all questions at once, paged KV, prefix cache, FlashInfer.
G2="--gsm8k 100 --baseline results/g2_${NAME}_hf.json"
step g2_ours 30m "$PY benchmarks/g2_quality.py --model-dir $M --ppl-tokens 4096 $G2"
step g2_final 30m "PYTHONPATH=../minillm-m6/src $PY benchmarks/g2_quality.py --model-dir $M --engine final $G2"

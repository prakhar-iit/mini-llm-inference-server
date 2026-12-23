# Shared by the session scripts that run ON the instance; source it after setting OUT (the logs' directory).
#
#   step <name> <timeout> <command>   run one step: log, pass marker, GPU log, upload to S3
#   begin                             check that S3 can be written; from here on the instance stops when the script ends
#
# Settings: DRY_RUN=1 only prints the steps; KEEP_UP=1 doesn't stop the instance; S3_RESULTS=s3://<bucket>/<run name>;
# FRESH=1 refuses an S3 name that already holds a run; MAX_MINUTES=<n> stops the instance after n minutes whatever happens.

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
    sudo shutdown -c 2>/dev/null; sudo shutdown -h +15 "session finished"
    echo "Instance stops in 15 minutes (cancel: sudo shutdown -c)."
  fi
}

begin() {
  trap finish EXIT
  if [[ -z "${DRY_RUN:-}" ]]; then
    rm -f "$OUT/finished"
    if [[ -n "${MAX_MINUTES:-}" && -z "${KEEP_UP:-}" ]]; then sudo shutdown -h "+$MAX_MINUTES" "time limit of the session" || exit 1; fi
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
}

#!/usr/bin/env bash
# CIFAR-10-C blur/weather/digital stream runs: one worker per free GPU (GPU 0 is used by another user), shared queue.
#   cd new_experiments/2026-12-02_cifar10c_noise_streams && setsid nohup bash run_group_queue.sh > logs/group_queue.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
PY=~/miniconda3/envs/RAMEN/bin/python
QUEUE=logs/group_queue.txt
: > "$QUEUE"
for seed in 0 1 2 3 4; do
  for group in blur weather digital; do
    for proto in independent seq_fwd seq_rev mixed; do echo "$seed $group $proto" >> "$QUEUE"; done
  done
done
for group in blur weather digital; do echo "0 $group mixed_fp32" >> "$QUEUE"; done

worker() {
  local gpu=$1 job status log
  while true; do
    job=$(flock "$QUEUE.lock" bash -c "head -n1 '$QUEUE'; sed -i 1d '$QUEUE'")
    [ -z "$job" ] && break
    set -- $job
    log="logs/group_s${1}_${2}_${3}.log"
    echo "[$(date +%H:%M:%S)] gpu$gpu start $job"
    CUDA_VISIBLE_DEVICES=$gpu $PY run_group_streams.py "$1" "$2" "$3" > "$log" 2>&1
    status=$?
    echo "[$(date +%H:%M:%S)] gpu$gpu done  $job (exit $status): $(grep 'CIFAR10C-group' "$log")"
  done
}
worker 1 & worker 2 &
wait
echo "[$(date +%H:%M:%S)] all jobs done"

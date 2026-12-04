#!/usr/bin/env bash
# CIFAR-10-C noise-stream runs: one worker per free GPU (GPU 0 is used by another user) pulling from a shared queue.
#   cd new_experiments/2026-12-02_cifar10c_noise_streams && setsid nohup bash run_queue.sh > logs/queue.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
PY=~/miniconda3/envs/RAMEN/bin/python
QUEUE=logs/queue.txt
: > "$QUEUE"
echo "0 NoAdapt" >> "$QUEUE"
for seed in 0 1 2 3 4; do
  for run in independent seq_GSI seq_ISG mixed_noise; do echo "$seed $run" >> "$QUEUE"; done
done
for run in independent_fp32 seq_GSI_fp32 mixed_noise_fp32; do echo "0 $run" >> "$QUEUE"; done

worker() {
  local gpu=$1 job status
  while true; do
    job=$(flock "$QUEUE.lock" bash -c "head -n1 '$QUEUE'; sed -i 1d '$QUEUE'")
    [ -z "$job" ] && break
    set -- $job
    echo "[$(date +%H:%M:%S)] gpu$gpu start $job"
    CUDA_VISIBLE_DEVICES=$gpu $PY run_noise_streams.py "$1" "$2" > "logs/s${1}_${2}.log" 2>&1
    status=$?
    echo "[$(date +%H:%M:%S)] gpu$gpu done  $job (exit $status): $(grep 'CIFAR10C-noise' "logs/s${1}_${2}.log")"
  done
}
worker 1 & worker 2 &
wait
echo "[$(date +%H:%M:%S)] all jobs done"

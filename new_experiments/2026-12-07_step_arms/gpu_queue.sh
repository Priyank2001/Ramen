#!/usr/bin/env bash
# Launch queued jobs one by one, each on the first GPU (0-2) with at least NEED_MIB free memory.
# The GPUs are shared with other users' long-running servers, so jobs wait instead of failing with OOM.
#   setsid nohup bash gpu_queue.sh > logs/gpu_queue.log 2>&1 < /dev/null &
# Each job is "<need_MiB>|<workdir>|<command>"; the command gets CUDA_VISIBLE_DEVICES set.
PY=~/miniconda3/envs/RAMEN/bin/python
SA=/home/liyana/priyank/Projects/Ramen/new_experiments/2026-12-07_step_arms
DK=/home/liyana/priyank/Projects/Ramen/new_experiments/2026-11-26_dino_keys

JOBS=(
  "15000|$SA|$PY run_step_sweep.py ImageNetC5K 0 --smoke smoke --capacity 10 > logs/smoke_ImageNetC5K.log 2>&1 && $PY run_step_sweep.py ImageNetC5K 0 > logs/ImageNetC5K_s0.log 2>&1"
  "15000|$DK|$PY run_dino_keys.py DomainNet 2 --runs dk_dino_weight > logs/DomainNet_s2_dino_weight.log 2>&1"
  "14000|$SA|$PY run_step_sweep.py DomainNet 0 --smoke smoke --capacity 30 > logs/smoke_DomainNet.log 2>&1 && $PY run_step_sweep.py DomainNet 0 > logs/DomainNet_s0.log 2>&1"
  "15000|$DK|$PY run_dino_keys.py DomainNet 3 --runs dk_dino_weight > logs/DomainNet_s3_dino_weight.log 2>&1"
  "15000|$DK|$PY run_dino_keys.py DomainNet 4 --runs dk_dino_weight > logs/DomainNet_s4_dino_weight.log 2>&1"
)

declare -A PID   # GPU index -> pid of the job we launched there (at most one of ours per GPU)

free_gpu() {  # prints a GPU with >= $1 MiB free and no live job of ours, most free first; else nothing
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r |
  while IFS=', ' read -r i f; do
    p=${PID[$i]:-}
    if [ "$f" -ge "$1" ] && { [ -z "$p" ] || ! kill -0 "$p" 2>/dev/null; }; then echo "$i"; break; fi
  done
}

for job in "${JOBS[@]}"; do
  IFS='|' read -r need dir cmd <<< "$job"
  while true; do
    g=$(free_gpu "$need")
    [ -n "$g" ] && break
    sleep 120
  done
  echo "[$(date +%H:%M:%S)] GPU $g -> ($dir) $cmd"
  cd "$dir" && CUDA_VISIBLE_DEVICES=$g setsid bash -c "$cmd" < /dev/null > /dev/null 2>&1 &
  PID[$g]=$!
  sleep 120
done
wait
echo "[$(date +%H:%M:%S)] all jobs finished"

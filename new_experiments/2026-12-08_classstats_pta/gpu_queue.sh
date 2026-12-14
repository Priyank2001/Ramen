#!/bin/bash
# Wait until GPU $1 has < 3,000 MiB in use (the A5000s are shared with other runs), then run the remaining args.
#   setsid nohup bash gpu_queue.sh 1 "python run_classstats.py CIFAR10C 0" > logs/queue_gpu1.log 2>&1 < /dev/null &
gpu=$1; shift
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $gpu)" -lt 3000 ]; do sleep 60; done
echo "[$(date +%H:%M:%S)] GPU $gpu free, starting"
export HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen CUDA_VISIBLE_DEVICES=$gpu
for cmd in "$@"; do
  echo "[$(date +%H:%M:%S)] $cmd"
  eval "$cmd"
done
echo "[$(date +%H:%M:%S)] queue done"

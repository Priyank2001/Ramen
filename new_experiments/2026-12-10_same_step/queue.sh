#!/bin/bash
# Waits for the dist_keep_t3 DomainNet seeds to free both GPUs, then: smoke (must pass) -> full runs, one process per GPU.
#   setsid nohup bash queue.sh > logs/queue.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
STACK=../2026-12-09_dist_keep_t3_domainnet/logs
echo "[$(date +%T)] waiting for the stack seeds to finish"
until grep -q '^done' $STACK/seeds_gpu0.log && grep -q '^done' $STACK/seeds_gpu1.log; do
  if grep -q 'Error\|Traceback' $STACK/seeds_gpu0.log $STACK/seeds_gpu1.log; then echo "stack job failed; GPUs may be free"; break; fi
  sleep 60
done
sleep 30   # let the processes release GPU memory
echo "[$(date +%T)] GPUs free: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
rm -rf smoke/*
CUDA_VISIBLE_DEVICES=0 $PY run_same_step.py EuroSAT --smoke > logs/smoke_EuroSAT.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY run_same_step.py ImageNetC5K --smoke > logs/smoke_ImageNetC5K.log 2>&1 &
wait
grep -q '^done' logs/smoke_EuroSAT.log && grep -q '^done' logs/smoke_ImageNetC5K.log || { echo "[$(date +%T)] SMOKE FAILED"; exit 1; }
echo "[$(date +%T)] smoke passed: $(grep 'arm ramen' logs/smoke_*.log | tr '\n' ' ')"
CUDA_VISIBLE_DEVICES=0 $PY run_same_step.py ImageNetC5K,EuroSAT > logs/full_gpu0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY run_same_step.py DomainNet > logs/full_gpu1.log 2>&1 &
wait
grep -q '^done' logs/full_gpu0.log && grep -q '^done' logs/full_gpu1.log || { echo "[$(date +%T)] FULL RUN FAILED"; exit 1; }
echo "[$(date +%T)] all done"

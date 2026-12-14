#!/bin/bash
# Smoke (must pass: ramen32 == repo Ramen, temporary+all == ramen32) -> full seed-0 runs, one process per GPU.
#   setsid nohup bash queue.sh > logs/queue.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
rm -rf smoke/*
echo "[$(date +%T)] smoke"
(CUDA_VISIBLE_DEVICES=0 $PY run_error_admission.py EuroSAT,CIFAR10C --smoke && CUDA_VISIBLE_DEVICES=0 $PY smoke_undo_check.py CIFAR10C) > logs/smoke_gpu0.log 2>&1 &
(CUDA_VISIBLE_DEVICES=1 $PY run_error_admission.py ImageNetC5K,DomainNet --smoke && CUDA_VISIBLE_DEVICES=1 $PY smoke_undo_check.py ImageNetC5K) > logs/smoke_gpu1.log 2>&1 &
wait
[ "$(grep -c '^done' logs/smoke_gpu0.log)" = 2 ] && [ "$(grep -c '^done' logs/smoke_gpu1.log)" = 2 ] || { echo "[$(date +%T)] SMOKE FAILED"; exit 1; }
echo "[$(date +%T)] smoke passed: $(grep -h '==' logs/smoke_gpu*.log | tr '\n' ' ')"
CUDA_VISIBLE_DEVICES=0 $PY run_error_admission.py ImageNetC5K,EuroSAT,CIFAR10C > logs/full_gpu0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY run_error_admission.py DomainNet > logs/full_gpu1.log 2>&1 &
wait
grep -q '^done' logs/full_gpu0.log && grep -q '^done' logs/full_gpu1.log || { echo "[$(date +%T)] FULL RUN FAILED"; exit 1; }
echo "[$(date +%T)] all done"

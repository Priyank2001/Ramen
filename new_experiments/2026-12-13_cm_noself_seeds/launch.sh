#!/bin/bash
# Smoke gate (n=200) and full seed-0 gate (ImageNetV2, EuroSAT) on GPU 1; only if both print GATE OK,
# start one worker per GPU on jobs.txt (cm_noself seeds 1-4).
# Usage: setsid nohup bash launch.sh > logs/launch.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
echo "$(date '+%F %T') smoke"
CUDA_VISIBLE_DEVICES=1 $PY run_ns.py smoke > logs/smoke.log 2>&1 || { echo "smoke failed: not launching"; exit 1; }
echo "$(date '+%F %T') gate"
CUDA_VISIBLE_DEVICES=1 $PY run_ns.py gate > logs/gate.log 2>&1 || { echo "gate failed: not launching"; exit 1; }
cp jobs.txt jobs_queue.txt
echo "$(date '+%F %T') workers"
bash worker.sh 0 > logs/worker_0.log 2>&1 &
bash worker.sh 1 > logs/worker_1.log 2>&1 &
wait
echo "$(date '+%F %T') all seeds done"

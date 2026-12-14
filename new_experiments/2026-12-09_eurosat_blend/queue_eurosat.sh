#!/bin/bash
# Runs after the ImageNet-C seed jobs (2026-12-08_domain_oracle/run_seeds.py) free the GPUs: each GPU waits for its
# seed chain's 'done'. GPU 0: smoke, then (sanity OK) EuroSAT seeds 0-2; GPU 1: waits for the smoke too, then seeds 3-4.
cd "$(dirname "$0")"
PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
wait_done() { until grep -q '^done' "$1" 2>/dev/null; do sleep 60; done; }
gpu=$1
if [ "$gpu" = 0 ]; then
  wait_done ../2026-12-08_domain_oracle/logs/seeds_gpu0.log
  CUDA_VISIBLE_DEVICES=0 $PY run_blend.py EuroSAT 0 --smoke > logs/smoke.log 2>&1
  grep -q '^done' logs/smoke.log || { echo 'smoke failed: not launching full runs'; exit 1; }
  CUDA_VISIBLE_DEVICES=0 $PY run_blend.py EuroSAT 0 1 2 --quiet > logs/eurosat_gpu0.log 2>&1
else
  wait_done ../2026-12-08_domain_oracle/logs/seeds_gpu1.log
  until grep -q -E '^(done|SANITY FAILED)|Error' logs/smoke.log 2>/dev/null; do sleep 60; done
  grep -q '^done' logs/smoke.log || { echo 'smoke failed: not launching full runs'; exit 1; }
  CUDA_VISIBLE_DEVICES=1 $PY run_blend.py EuroSAT 3 4 --quiet > logs/eurosat_gpu1.log 2>&1
fi

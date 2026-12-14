#!/bin/bash
# Whole plan (README "Screen, then seeds"), one process per GPU. Launch detached:
#   setsid nohup bash queue.sh > logs/queue.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
# seed 0: T3 on GPU 0, dk_t3 on GPU 1
CUDA_VISIBLE_DEVICES=0 $PY run_stack.py DomainNet 0 --names=T3 > logs/s0_gpu0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY run_stack.py DomainNet 0 --names=dk_t3 > logs/s0_gpu1.log 2>&1 &
wait
grep -q '^done' logs/s0_gpu0.log && grep -q '^done' logs/s0_gpu1.log || { echo "seed 0 failed"; exit 1; }
CUDA_VISIBLE_DEVICES="" $PY st_analyse.py --gate 0 || exit 0
# seeds 1-4: two seeds per GPU, T3 then dk_t3 within each seed
CUDA_VISIBLE_DEVICES=0 $PY run_stack.py DomainNet 1 2 > logs/seeds_gpu0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY run_stack.py DomainNet 3 4 > logs/seeds_gpu1.log 2>&1 &
wait
grep -q '^done' logs/seeds_gpu0.log && grep -q '^done' logs/seeds_gpu1.log || { echo "seeds 1-4 failed"; exit 1; }
CUDA_VISIBLE_DEVICES="" $PY st_analyse.py > logs/analyse.log 2>&1
echo "all done"

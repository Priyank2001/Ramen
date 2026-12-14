#!/bin/bash
# Wait for 2026-12-12_dino_push_all's clean timing pass (logs/all.done), then: smoke gates on GPU 1, then the full
# seed-0 probe, GPU 0: ImageNetV2, EuroSAT, ImageNetC5K, ImageNetVariants; GPU 1: CIFAR100C, DomainNet.
# Usage: setsid nohup bash after_timing.sh > logs/after_timing.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
until [ -e ../2026-12-12_dino_push_all/logs/all.done ]; do sleep 60; done
PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
echo "$(date '+%F %T') smoke start"
CUDA_VISIBLE_DEVICES=1 $PY run_mech.py smoke ImageNetC5K,EuroSAT,CIFAR100C > logs/smoke.log 2>&1
RC=$?
echo "$(date '+%F %T') smoke done (exit $RC)"
if [ $RC -ne 0 ] || [ "$(grep -c 'SMOKE OK' logs/smoke.log)" -ne 3 ]; then echo "smoke failed: not launching"; exit 1; fi
bash -c "CUDA_VISIBLE_DEVICES=0 $PY run_mech.py run ImageNetV2,EuroSAT,ImageNetC5K,ImageNetVariants > logs/run_gpu0.log 2>&1; touch logs/gpu0.done" &
bash -c "CUDA_VISIBLE_DEVICES=1 $PY run_mech.py run CIFAR100C,DomainNet > logs/run_gpu1.log 2>&1; touch logs/gpu1.done" &
wait
echo "$(date '+%F %T') all runs done"

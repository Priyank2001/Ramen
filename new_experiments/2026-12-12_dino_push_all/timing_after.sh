#!/bin/bash
# After both workers finish: clean wall-clock pass, one job at a time on GPU 0, nothing else running.
cd "$(dirname "$0")"
until [ -e logs/worker_0.done ] && [ -e logs/worker_1.done ]; do sleep 60; done
PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen CUDA_VISIBLE_DEVICES=0 /home/liyana/anaconda3/envs/tta/bin/python"
for DS in EuroSAT Aircraft ImageNetV2 ImageNetC5K ImageNetVariants CIFAR100C DomainNet; do
  echo "$(date '+%F %T') timing $DS"
  $PY run_all.py timing $DS > logs/timing_$DS.log 2>&1
  echo "$(date '+%F %T') timing $DS done (exit $?)"
done
$PY run_all.py summary > logs/summary.log 2>&1
touch logs/all.done

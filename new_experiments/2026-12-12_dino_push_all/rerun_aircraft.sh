#!/bin/bash
# After the clean timing pass: rerun the Aircraft seed-0 sweep (crashed on the partial last batch before the
# recent_B fix in SweepWithSpeed._bench_step), then the summary.
cd "$(dirname "$0")"
until [ -e logs/all.done ]; do sleep 60; done
PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen CUDA_VISIBLE_DEVICES=0 /home/liyana/anaconda3/envs/tta/bin/python"
mv logs/sweep_Aircraft.log logs/sweep_Aircraft_crashed_partial_batch.log
$PY run_all.py sweep Aircraft > logs/sweep_Aircraft.log 2>&1; RC=$?
echo "$(date '+%F %T') sweep Aircraft rerun (exit $RC)"
$PY run_all.py summary > logs/summary.log 2>&1
touch logs/aircraft.done

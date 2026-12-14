#!/bin/bash
# Pull jobs from jobs_queue.txt (one run_all.py argument line each) until empty; one worker per GPU.
# Usage: setsid nohup bash worker.sh <gpu> > logs/worker_<gpu>.log 2>&1 &
cd "$(dirname "$0")"
GPU=$1
PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen CUDA_VISIBLE_DEVICES=$GPU /home/liyana/anaconda3/envs/tta/bin/python"
while true; do
  JOB=$(flock jobs_queue.txt bash -c 'head -n1 jobs_queue.txt; sed -i 1d jobs_queue.txt')
  [ -z "$JOB" ] && break
  TAG=$(echo "$JOB" | tr ' ,' '__')
  echo "$(date '+%F %T') GPU$GPU START $JOB"
  $PY run_all.py $JOB > logs/$TAG.log 2>&1
  RC=$?   # capture before $(date) resets $?
  echo "$(date '+%F %T') GPU$GPU END   $JOB (exit $RC)"
done
touch logs/worker_${GPU}.done
echo "$(date '+%F %T') GPU$GPU queue empty"

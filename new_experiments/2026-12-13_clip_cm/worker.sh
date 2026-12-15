#!/bin/bash
# Pull "<dataset> <seeds>" lines from jobs_queue.txt until empty; one worker per GPU.
# Usage: setsid nohup bash worker.sh <gpu> > logs/worker_<gpu>.log 2>&1 &
cd "$(dirname "$0")"
GPU=$1
PY="env CUDA_VISIBLE_DEVICES=$GPU /home/priyank1/miniconda3/envs/RAMEN/bin/python"
while true; do
  JOB=$(flock jobs_queue.txt bash -c 'head -n1 jobs_queue.txt; sed -i 1d jobs_queue.txt')
  [ -z "$JOB" ] && break
  TAG=$(echo "$JOB" | tr ' ,' '__')
  echo "$(date '+%F %T') GPU$GPU START $JOB"
  $PY run_cc.py seeds $JOB > logs/seeds_$TAG.log 2>&1
  RC=$?
  echo "$(date '+%F %T') GPU$GPU END   $JOB (exit $RC)"
done
touch logs/worker_${GPU}.done
echo "$(date '+%F %T') GPU$GPU queue empty"

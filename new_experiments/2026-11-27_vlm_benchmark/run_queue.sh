#!/bin/bash
# Run a queue of benchmark jobs one after another on one GPU; each job logs to logs/<dataset>_s<seed>_bs<bs>_<run>.log.
# A job whose result is already cached returns immediately (the harness loads the cache).
#   usage: run_queue.sh <gpu> <seed> <job> [<job> ...]      job = <dataset>:<run>:<bs>, e.g. DTD:Ramen:1
# Launch detached: setsid nohup ./run_queue.sh 0 0 DTD:NoAdapt:100 DTD:Ramen:1 > logs/queue_gpu0.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
GPU=$1; SEED=$2; shift 2
for job in "$@"; do
  IFS=: read -r DS RUN BS <<< "$job"
  LOG=logs/${DS}_s${SEED}_bs${BS}_${RUN}.log
  echo "$(date '+%F %T') start $job"
  CUDA_VISIBLE_DEVICES=$GPU ~/miniconda3/envs/RAMEN/bin/python run_benchmark.py "$DS" "$SEED" "$RUN" --bs "$BS" > "$LOG" 2>&1
  echo "$(date '+%F %T') exit $? $job: $(grep -E 'accuracy' "$LOG" | tail -1)"
done
echo "$(date '+%F %T') QUEUE DONE"

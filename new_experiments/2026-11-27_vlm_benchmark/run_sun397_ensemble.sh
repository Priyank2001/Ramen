#!/bin/bash
# Post-hoc SUN397 run with the 7-template ensemble (see benchmark_specs.py), on GPU 1 once both GPU-1 seed-0 queues are done.
cd "$(dirname "$0")"
until grep -q "QUEUE DONE" logs/queue_s0_gpu1b.log && grep -q "QUEUE DONE" logs/queue_s0_gpu1c.log; do sleep 60; done
./run_queue.sh 1 0 SUN397Ensemble:NoAdapt:100 SUN397Ensemble:Ramen:1 SUN397Ensemble:Ramen:100

"""
With k = 1 (ImageNet-C), queue-level RamenNearestQueues and domain_oracle's entry-level keep_nearest are the same rule:
both must give the same predictions on 100.00% of the smoke images (200 per corruption, seed 0, same q).

    $PY check_k1.py      # exit 1 on any difference
"""
import sys

from dk_experiment import DistKeepExperiment

e = DistKeepExperiment('ImageNetC5K', seed=0, smoke=True)
for name in ['Ramen', 'dist_keep', 'do_keep_nearest']:
    e.run(name)
sys.exit(0 if e.same_predictions('do_keep_nearest', 'dist_keep') else 1)

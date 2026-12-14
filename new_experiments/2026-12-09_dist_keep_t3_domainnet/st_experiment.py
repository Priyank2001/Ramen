"""
DistKeepExperiment (../2026-12-09_dist_keep_domainnet/dk_experiment.py) with this folder's runs and results dir.
Ramen, dist_keep and NoAdapt are read from the dist_keep folder's cache (same server, same stream); not re-run.

    from st_experiment import StackExperiment
    e = StackExperiment('DomainNet', seed=0)        # smoke=True: 200 images per domain, ./smoke
    e.run('T3'); e.run('dk_t3')
    e.same_predictions('T3', 'dkt3_off')             # must be 100.00% (smoke)
    p = e.parts()                                    # DistKeepExperiment on the cached Ramen / dist_keep runs
    p.accuracy('dist_keep'); e.accuracy('dk_t3'); e.kept_log('dk_t3')
"""
import os

from st_configs import DK_DIR, RUNS  # noqa: F401  (puts the dist_keep folder on the path)
from dk_experiment import DistKeepExperiment  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


class StackExperiment(DistKeepExperiment):

    def __init__(self, dataset, seed=0, smoke=False):
        super().__init__(dataset, seed=seed, smoke=smoke)
        self.exp.results_dir = os.path.join(HERE, 'smoke' if smoke else 'results')

    def run(self, name):
        if name not in RUNS:
            return super().run(name)          # Ramen / NoAdapt (smoke only; full runs are read via parts())
        if not self.is_cached(name) and not self.loaded:
            self.exp.load()
            self.loaded = True
        algo, cfg = RUNS[name]
        return self.exp.run(algo, name=name, cfg=cfg)

    def parts(self):
        """The cached Ramen, dist_keep and NoAdapt runs of the same seed (dist_keep folder)."""
        return DistKeepExperiment(self.dataset, seed=self.seed, smoke=self.smoke)

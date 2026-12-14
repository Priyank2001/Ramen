"""
Runs of the true-domain oracle (see README for the pre-registered tests D1 / D2).

    from do_configs import RUNS, FLOOR
    algo, cfg = RUNS['dom_retrieve']      # cfg still needs 'domain_order' (added by do_experiment)
"""
DATA_ROOT = '/home/liyana/priyank/data'
DATASETS = {'ImageNetC5K': dict(model='clip_vitbase16', num_workers=16)}
FLOOR = {'ImageNetC5K': 0.54}

_COMMON = {'active_set': 'all', 'log_queue': False}
RUNS = {
    # name: (algo, config overrides on cfg/<ds>/Ramen.yaml)
    'dom_off':       ('RamenDomainOracle', {**_COMMON, 'domain_oracle': 'none'}),       # == Ramen (smoke check)
    'dom_retrieve':  ('RamenDomainOracle', {**_COMMON, 'domain_oracle': 'retrieve', 'domain_labels': 'true'}),
    'rand_retrieve': ('RamenDomainOracle', {**_COMMON, 'domain_oracle': 'retrieve', 'domain_labels': 'shuffled'}),
    'dom_weight':    ('RamenDomainOracle', {**_COMMON, 'domain_oracle': 'weight', 'domain_labels': 'true'}),
    'rand_weight':   ('RamenDomainOracle', {**_COMMON, 'domain_oracle': 'weight', 'domain_labels': 'shuffled'}),
    # size-matched control for dom_weight (amendment after the smoke run): keep_prob is filled in by do_experiment
    # from dom_weight's kept share (mean of n_used / n_nonempty), so dom_weight must have run first
    'size_weight':   ('RamenDomainOracle', {**_COMMON, 'domain_oracle': 'keep_random'}),
    # follow-up 2 (README): beta sweep on Ramen's code path, and the label-free nearest-queue filter
    **{f'beta{b:g}': ('RamenDomainOracle', {**_COMMON, 'domain_oracle': 'none', 'beta': float(b)})
       for b in (2.5, 5, 10, 20)},
    'dist_keep':     ('RamenDomainOracle', {**_COMMON, 'domain_oracle': 'keep_nearest'}),   # keep_prob from dom_weight
}
BETA_RUNS = ['beta5', 'beta10', 'dist_keep', 'beta2.5', 'beta20']
ORACLE_RUNS = ['dom_retrieve', 'rand_retrieve', 'dom_weight', 'rand_weight', 'size_weight']
TESTS = {'D1': ('dom_retrieve', 'rand_retrieve'), 'D2': ('dom_weight', 'size_weight')}   # D2 control amended

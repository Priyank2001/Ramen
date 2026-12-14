"""
Datasets, arms and pre-registered settings of the EuroSAT blend check (README "Pre-registered").

    from eb_configs import DATASETS, RUN_NAME, REC_CFG, PRIMARY, STACK
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_EXP = os.path.dirname(HERE)
DATA_ROOT = '/home/liyana/priyank/data'
RUN_NAME = 'blend_rec'              # RamenBlendRecorder; its pickle is a Ramen run of that seed

DATASETS = {
    # floor: 2 x (max - min) of Ramen over seeds 0-4 on the 3090 server; this server's own floor is reported too
    'EuroSAT': dict(model='clip_vitbase16', num_workers=4, floor=1.51,
                    ramen_s0=os.path.join(NEW_EXP, '2026-12-08_classstats_pta', 'results')),
}

GAMMAS = [0.1, 0.3, 0.5, 1.0]
REC_CFG = dict(gammas=GAMMAS, prior_count=1.0, max_count=100.0)   # = ClassStats sweep (STATS) values
PRIMARY = 'ramen_g0.5'              # gamma = 0.5: best gamma of the ClassStats sweep on EuroSAT seed 0 (post hoc)

# knn then pc, the pre-registered stack behind EuroSAT +7.02 (../2026-10-25_stacking/stack.py PRE): imported, not copied
STACK_DIR = os.path.join(NEW_EXP, '2026-10-25_stacking')
TRANSFORMS = ('', '+knn', '+pc', '+knn+pc')
SEEDS = [0, 1, 2, 3, 4]

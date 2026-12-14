"""Local method registry for 2026-12-07_step_arms (src/methods and cfg/ are never edited)."""
from methods import get_method_class as repo_method_class

from sa_methods import RamenStepSweep

LOCAL_METHODS = {'RamenStepSweep': RamenStepSweep}
BASE_CONFIG = {'RamenStepSweep': 'Ramen'}


def get_method_class(name):
    return LOCAL_METHODS.get(name) or repo_method_class(name)


def config_name(name):
    return BASE_CONFIG.get(name, name)

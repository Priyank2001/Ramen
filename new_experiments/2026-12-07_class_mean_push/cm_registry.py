"""Local method registry for 2026-12-07_class_mean_push (src/methods and cfg/ are never edited)."""
from methods import get_method_class as repo_method_class

from cm_methods import RamenClassMeanSweep

LOCAL_METHODS = {'RamenClassMeanSweep': RamenClassMeanSweep}
BASE_CONFIG = {'RamenClassMeanSweep': 'Ramen'}


def get_method_class(name):
    return LOCAL_METHODS.get(name) or repo_method_class(name)


def config_name(name):
    return BASE_CONFIG.get(name, name)

"""Local method registry for Priority 2 (leaves src/methods/__init__.py untouched)."""
from methods import get_method_class as repo_method_class
from dp_methods import RamenDinoPushSweep

LOCAL_METHODS = {'RamenDinoPushSweep': RamenDinoPushSweep}
BASE_CONFIG = {'RamenDinoPushSweep': 'Ramen'}


def get_method_class(name):
    return LOCAL_METHODS.get(name) or repo_method_class(name)


def config_name(name):
    return BASE_CONFIG.get(name, name)

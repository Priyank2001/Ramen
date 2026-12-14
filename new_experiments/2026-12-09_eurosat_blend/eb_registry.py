"""Local method registry for 2026-12-09_eurosat_blend (src/methods and cfg/ are never edited).

    from eb_registry import get_method_class, config_name
    get_method_class('RamenBlendRecorder'); config_name('RamenBlendRecorder') -> 'Ramen' (base YAML)
"""
from methods import get_method_class as repo_method_class

from eb_methods import RamenBlendRecorder

LOCAL_METHODS = {'RamenBlendRecorder': RamenBlendRecorder}
BASE_CONFIG = {name: 'Ramen' for name in LOCAL_METHODS}


def get_method_class(name):
    return LOCAL_METHODS.get(name) or repo_method_class(name)


def config_name(name):
    return BASE_CONFIG.get(name, name)

"""Local method registry for 2026-12-08_classstats_pta (src/methods and cfg/ are never edited).

    from cs_registry import get_method_class, config_name
    get_method_class('ClassStatsRamenPTA'); config_name('ClassStatsRamenPTA') -> 'Ramen' (base YAML: lr, templates)
"""
from methods import get_method_class as repo_method_class

from cs_methods import ClassStatsRamenPTA, RamenClassStatsSweep

LOCAL_METHODS = {'ClassStatsRamenPTA': ClassStatsRamenPTA, 'RamenClassStatsSweep': RamenClassStatsSweep}
BASE_CONFIG = {name: 'Ramen' for name in LOCAL_METHODS}


def get_method_class(name):
    return LOCAL_METHODS.get(name) or repo_method_class(name)


def config_name(name):
    return BASE_CONFIG.get(name, name)

"""Local method registry for 2026-12-09_photo_leak (src/methods/__init__.py is never edited).

    from pl_registry import get_method_class, config_name     # RamenPhotoExclusion -> base YAML cfg/<ds>/Ramen.yaml
"""
from methods import get_method_class as repo_method_class  # src/ is on the path once ramen_analysis is imported

from pl_methods import RamenPhotoExclusion

LOCAL_METHODS = {'RamenPhotoExclusion': RamenPhotoExclusion}
BASE_CONFIG = {name: 'Ramen' for name in LOCAL_METHODS}


def get_method_class(name):
    return LOCAL_METHODS.get(name) or repo_method_class(name)


def config_name(name):
    return BASE_CONFIG.get(name, name)

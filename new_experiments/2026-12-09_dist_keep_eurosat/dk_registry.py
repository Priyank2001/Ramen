"""Methods defined in this folder (and domain_oracle's, for check_k1.py), looked up before the repo's own."""
import os
import sys

from methods import get_method_class as repo_method_class  # src/ is on the path once ramen_analysis is imported

sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '2026-12-08_domain_oracle'))
from do_methods import RamenDomainOracle  # noqa: E402

from dk_methods import RamenNearestQueues  # noqa: E402

LOCAL_METHODS = {'RamenNearestQueues': RamenNearestQueues, 'RamenDomainOracle': RamenDomainOracle}
BASE_CONFIG = {name: 'Ramen' for name in LOCAL_METHODS}   # cfg/<dataset>/Ramen.yaml; no YAML is added under cfg/


def get_method_class(name):
    return LOCAL_METHODS.get(name) or repo_method_class(name)


def config_name(name):
    return BASE_CONFIG.get(name, name)

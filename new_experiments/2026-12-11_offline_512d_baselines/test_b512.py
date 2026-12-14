"""Unit tests for offline 512-D adapters: exactness against brute-force formulas and strict causality.

Usage:
    /home/liyana/anaconda3/envs/tta/bin/python test_b512.py
"""
import numpy as np
import torch

from b512_configs import METHODS
from b512_methods import build_adapter


def _synthetic(n=250, c=5, d=16, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(c, d)).astype(np.float32)
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    F = rng.normal(size=(n, d)).astype(np.float32)
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    S = (100.0 * (F @ W.T)).astype(np.float32)
    return F, S, W


def test_causality():
    """Perturbing samples after index t must not change any prediction at indices < t."""
    F, S, W = _synthetic(n=250, c=5, d=16, seed=42)
    t = 200  # batch boundary for TransCLIP (bs=100)
    F2, S2 = F.copy(), S.copy()
    rng = np.random.default_rng(999)
    F2[t:] = rng.normal(size=F2[t:].shape).astype(np.float32)
    F2[t:] /= np.linalg.norm(F2[t:], axis=1, keepdims=True)
    S2[t:] = (100.0 * (F2[t:] @ W.T)).astype(np.float32)

    for name, spec in METHODS.items():
        adapter = build_adapter(spec['cls'], spec['cfg'])
        p1, _ = adapter.run(F, S, W, device='cpu')
        p2, _ = adapter.run(F2, S2, W, device='cpu')
        assert np.array_equal(p1[:t], p2[:t]), f'Causality violated in {name}!'
    print('PASS: causality (all 7 adapters)')


def test_bca_identity_when_disabled():
    """BCA with update_la=False, update_pa=False must match Identity 100%."""
    F, S, W = _synthetic(n=100, c=5, d=16, seed=7)
    p_id, _ = build_adapter('IdentityAdapter', {}).run(F, S, W, device='cpu')
    p_bca, st = build_adapter(
        'BCAAdapter', dict(tau=0.30, n1=30000.0, n2=10.0, update_la=False, update_pa=False)
    ).run(F, S, W, device='cpu')
    assert np.array_equal(p_id, p_bca), 'BCA disabled != Identity'
    assert abs(st['v_diag_mean'] - 1.0) < 1e-6
    print('PASS: BCA disabled == Identity')


def test_tda_zero_alpha_equals_identity():
    """TDA with pos_alpha=0, neg_alpha=0 must match Identity 100%."""
    F, S, W = _synthetic(n=100, c=5, d=16, seed=8)
    p_id, _ = build_adapter('IdentityAdapter', {}).run(F, S, W, device='cpu')
    cfg = dict(METHODS['tda']['cfg'], pos_alpha=0.0, neg_alpha=0.0)
    p_tda, _ = build_adapter('TDAAdapter', cfg).run(F, S, W, device='cpu')
    assert np.array_equal(p_id, p_tda), 'TDA alpha=0 != Identity'
    print('PASS: TDA alpha=0 == Identity')


def test_dmn_zero_alpha_d_equals_identity():
    """DMN-ZS with alpha_d=0 must match Identity 100%."""
    F, S, W = _synthetic(n=100, c=5, d=16, seed=9)
    p_id, _ = build_adapter('IdentityAdapter', {}).run(F, S, W, device='cpu')
    cfg = dict(METHODS['dmn_zs']['cfg'], alpha_t=1.0, alpha_d=0.0)
    p_dmn, _ = build_adapter('DMNZSAdapter', cfg).run(F, S, W, device='cpu')
    assert np.array_equal(p_id, p_dmn), 'DMN alpha_d=0 != Identity'
    print('PASS: DMN-ZS alpha_d=0 == Identity')


def test_transclip_iso_vs_diag_variance():
    """Isotropic TransCLIP must have var_ratio == 1.0; diagonal must be >= 1.0."""
    F, S, W = _synthetic(n=200, c=5, d=16, seed=10)
    _, st_iso = build_adapter('OnlineTransCLIPAdapter', METHODS['transclip_iso']['cfg']).run(F, S, W, device='cpu')
    _, st_diag = build_adapter('OnlineTransCLIPAdapter', METHODS['transclip_online']['cfg']).run(F, S, W, device='cpu')
    assert abs(st_iso['median_var_ratio'] - 1.0) < 1e-5, st_iso
    assert st_diag['median_var_ratio'] > 1.0, st_diag
    print(f"PASS: TransCLIP var_ratio iso={st_iso['median_var_ratio']:.3f}, diag={st_diag['median_var_ratio']:.3f}")


if __name__ == '__main__':
    test_causality()
    test_bca_identity_when_disabled()
    test_tda_zero_alpha_equals_identity()
    test_dmn_zero_alpha_d_equals_identity()
    test_transclip_iso_vs_diag_variance()
    print('ALL UNIT TESTS PASSED')

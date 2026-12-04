"""
CPU check: TwoSpaceCache with one space behaves exactly like Ramen's PriorityCache (insert, evict, query).

    python test_cache.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))
sys.path.insert(0, HERE)
from methods.Ramen import PriorityCache  # noqa: E402

from dk_cache import TwoSpaceCache  # noqa: E402


def check(seed, cap=7, n=60, dim=16, vdim=5, topk=4):
    g = torch.Generator().manual_seed(seed)
    a = PriorityCache(cap, dim, vdim, 'cpu', torch.float32)
    b = TwoSpaceCache(cap, dim, dim, vdim, 'cpu', torch.float32, same_space=True)
    c = TwoSpaceCache(cap, dim, 3, vdim, 'cpu', torch.float32, same_space=False)
    for t in range(n):
        k, v = torch.randn(1, dim, generator=g), torch.randn(1, vdim, generator=g)
        e = torch.rand(1, generator=g)
        p = torch.tensor([float(t if t % 5 else t - 9)])          # some stale priorities: they must be rejected
        a.add(k, v, e, p)
        b.add(k, v, e, p, tags=torch.tensor([t % 3]), ids=torch.tensor([t]))
        c.add(k, v, e, p, weight_keys=torch.zeros(1, 3), tags=torch.tensor([t % 3]), ids=torch.tensor([t]))
        q = torch.randn(3, dim, generator=g)
        va, _, ea, da = a.query(q, topk)
        vb, eb, wb, db, _, ib = b.query2(q, None, topk)
        vc, ec, wc, dc, _, ic = c.query2(q, torch.zeros(3, 3), topk)
        assert torch.equal(va, vb) and torch.equal(ea, eb) and torch.equal(da, db) and torch.equal(wb, db)
        assert torch.equal(va, vc) and torch.equal(da, dc) and torch.equal(ib, ic) and (wc == 0).all()
        assert a.size == b.size == c.size
    assert torch.equal(a.keys, b.keys) and torch.equal(a.priorities, b.priorities)


if __name__ == '__main__':
    for s in range(20):
        check(s)
    print('TwoSpaceCache == PriorityCache on 20 random insert/evict/query sequences')

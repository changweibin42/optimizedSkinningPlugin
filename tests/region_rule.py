# -*- coding: utf-8 -*-
r"""Region definition driven by measured feasibility, not by a fixed station band.

Measured at 140 degrees (tests/region_map.py):

  station  -4.68..-3.24   move 0.000..0.05   sv < 0.01    dc up to 229  NOT feasible
  station  -3.12..-2.76   move 0.08..0.15    sv 0.013..0.031   dc 16.0  borderline
  station  -2.64..+4.68   move up to 0.148   sv > 0.038  dc <= 14.7  feasible
  station  around 0       move 0.05          sv 0.658    dc 1.5    feasible, cheap

So the core is every ring whose target move is non-trivial AND whose direct
solve stays within budget. The infeasible outer band gets a short blend back to
algorithm 5, because its move is small enough that reverting costs little.
"""
import numpy as np


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def classify(ring_st, ring_move, ring_dc, budget, move_eps=1e-4,
             blend_rings=2):
    """Return per-ring alpha: 1 where the direct solve is used, 0 for alg5.

    ring_st / ring_move / ring_dc are per-ring arrays of length RINGS.
    """
    n = len(ring_st)
    alpha = np.zeros(n)
    need = ring_move > move_eps
    feasible = need & (ring_dc <= budget)
    alpha[feasible] = 1.0

    # infeasible but needing to move: blend from the adjacent feasible ring
    infeasible = need & ~feasible
    for k in range(n):
        if not infeasible[k]:
            continue
        # distance to the nearest feasible ring
        near = np.nonzero(feasible)[0]
        if len(near) == 0:
            continue
        d = int(np.min(np.abs(near - k)))
        alpha[k] = smoothstep(1.0 - d / float(blend_rings + 1))

    # widen the transition slightly on both sides of the core for continuity
    core = alpha >= 1.0
    if core.any():
        lo, hi = int(np.nonzero(core)[0].min()), int(np.nonzero(core)[0].max())
        for d in range(1, blend_rings + 1):
            for k, w in ((lo - d, d), (hi + d, d)):
                if 0 <= k < n and alpha[k] == 0.0 and not need[k]:
                    alpha[k] = 0.0    # keep untouched rings untouched
    return alpha

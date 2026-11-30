# -*- coding: utf-8 -*-
r"""Local solve driven by measured feasibility.

The core is every ring whose shape target actually moves AND whose direct solve
stays within budget. Rings whose target moves but whose response is too weak get
a short blend back to algorithm 5, which costs little there because the required
move is small. Everything else keeps the algorithm 5 offset.

Per pose:
  1. p0     = alg0 output
  2. p_alg5 = automatic alg5 output
  3. p*     = RedlineShape(p_alg5, p0, bend)
  4. A      = measured response (zero offset + three unit axis offsets)
  5. dc_alg5 = A^+ (p_alg5 - p0), validated by reconstructing p_alg5
  6. dc_star = A^+ (p* - p0), evaluated over a superset that may be infeasible
  7. per-ring decision from measured move vs measured dc, alpha blend
  8. dc = (1-alpha) dc_alg5 + alpha dc_star, capped to the budget

    mayapy tests/local_solve.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import redline_shape as rs  # noqa: E402
import region_rule as rr  # noqa: E402

SCENE = r"D:\maya2024\scenes\ndj\test09.ma"
CASE = Path(r"D:\tmp\ocd_case3.json")
SKIN = "optimizedSkinCluster1"
CHILD = "L_Ankle_jnt"
SIDES, RINGS = 80, 201
BUDGET = 16.0
ANGLES = (118.0, 120.0, 125.0, 130.0, 135.0, 140.0, 147.0)


def pinv_apply(A, vec, idx=None):
    n = len(vec)
    dc = np.zeros((n, 3))
    sel = np.arange(n) if idx is None else np.asarray(idx)
    for i in sel:
        Ai = np.asarray(A[i], float)
        U, S, Vt = np.linalg.svd(Ai)
        Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
        dc[i] = (Vt.T @ np.diag(Sinv) @ U.T) @ vec[i]
    return dc


def main():
    import maya.standalone
    maya.standalone.initialize(name="python")
    try:
        import maya.cmds as mc
        import maya.api.OpenMaya as om

        mc.loadPlugin("optimizedSkinningPlugin.mll", quiet=True)
        mc.file(SCENE, open=True, force=True)

        with CASE.open(encoding="utf-8") as fh:
            case = json.load(fh)
        bind = np.asarray(case["mesh"]["bindPoints"], float)
        n = len(bind)

        src = mc.listRelatives("pCylinderTarget", shapes=True,
                               noIntermediate=True, fullPath=True)[0]
        prev = mc.listRelatives("case3LiveOutlinePreview1", shapes=True,
                                noIntermediate=True, fullPath=True)[0]

        def read(sh):
            for _ in range(2):
                mc.dgeval(sh)
                mc.refresh(force=True)
            s = om.MSelectionList()
            s.add(sh)
            return np.asarray([[p.x, p.y, p.z] for p in om.MFnMesh(
                s.getDagPath(0)).getPoints(om.MSpace.kObject)])

        def inject(offsets):
            mc.setAttr(SKIN + ".algorithmType", 8)
            mc.setAttr(SKIN + ".corFitOffsets",
                       [float(v) for v in offsets.reshape(-1)],
                       type="doubleArray")
            mc.refresh(force=True)
            return read(src)

        shape = rs.RedlineShape(bind)
        aligned = shape.aligned
        ring_st = bind[aligned, 0].mean(axis=1)
        ring_start = np.arange(RINGS) * SIDES

        print("%7s %10s %10s %10s %10s %10s %10s %6s"
              % ("angle", "vs_star", "core_err", "blend_err", "rest_err",
                 "core_dc", "all_dc", "alpha1"))
        rows = []
        for ang in ANGLES:
            mc.setAttr(CHILD + ".rotateZ", ang)
            mc.refresh(force=True)

            mc.setAttr(SKIN + ".algorithmType", 0)
            mc.refresh(force=True)
            p0 = read(src)
            mc.setAttr(SKIN + ".algorithmType", 5)
            mc.refresh(force=True)
            p_alg5 = read(src)
            star = shape(p_alg5, p0, ang)

            cols = []
            for a in range(3):
                off = np.zeros((n, 3))
                off[:, a] = 1.0
                cols.append(inject(off) - p0)
            A = np.stack(cols, axis=2)

            dc_alg5 = pinv_apply(A, p_alg5 - p0)
            base_err = np.linalg.norm(
                p0 + np.einsum("nij,nj->ni", A, dc_alg5) - p_alg5, axis=1).max()

            move = np.linalg.norm(star - p_alg5, axis=1)
            # need the direct solve everywhere that might be used
            dc_star_all = pinv_apply(A, star - p0)
            mag_star = np.linalg.norm(dc_star_all, axis=1)

            ring_move = np.array([move[aligned[k]].max() for k in range(RINGS)])
            ring_dc = np.array([mag_star[aligned[k]].max() for k in range(RINGS)])
            alpha_ring = rr.classify(ring_st, ring_move, ring_dc, BUDGET)
            alpha = np.zeros(n)
            for k in range(RINGS):
                alpha[aligned[k]] = alpha_ring[k]

            a_ = alpha[:, None]
            dc = (1.0 - a_) * dc_alg5 + a_ * dc_star_all
            mag = np.linalg.norm(dc, axis=1)
            over = mag > BUDGET
            if over.any():
                dc[over] *= (BUDGET / mag[over])[:, None]
            mag = np.linalg.norm(dc, axis=1)
            p_out = inject(dc)

            core = np.nonzero(alpha_ring >= 1.0)[0]
            core_v = np.concatenate([np.arange(k * SIDES, (k + 1) * SIDES)
                                     for k in core]) if len(core) else np.zeros(0, int)
            blend = np.nonzero((alpha_ring > 0) & (alpha_ring < 1))[0]
            blend_v = np.concatenate([np.arange(k * SIDES, (k + 1) * SIDES)
                                      for k in blend]) if len(blend) else np.zeros(0, int)
            rest = np.setdiff1d(np.arange(n), np.r_[core_v, blend_v])

            e_vs = np.linalg.norm(p_out - star, axis=1).max()
            e_core = (np.linalg.norm(p_out[core_v] - star[core_v], axis=1).max()
                      if len(core_v) else 0.0)
            e_blend = (np.linalg.norm(p_out[blend_v] - star[blend_v], axis=1).max()
                       if len(blend_v) else 0.0)
            e_rest = (np.linalg.norm(p_out[rest] - p_alg5[rest], axis=1).max()
                      if len(rest) else 0.0)

            print("%7.1f %10.4f %10.2e %10.4f %10.2e %10.4f %10.4f %6d"
                  % (ang, e_vs, e_core, e_blend, e_rest,
                     mag[core_v].max() if len(core_v) else 0.0,
                     mag.max(), int(over.sum())))
            rows.append(dict(ang=ang, e_vs=e_vs, e_core=e_core, e_blend=e_blend,
                             e_rest=e_rest, core_dc=float(
                                 mag[core_v].max()) if len(core_v) else 0.0,
                             all_dc=float(mag.max()), capped=int(over.sum()),
                             n_core=len(core), n_blend=len(blend),
                             base=float(base_err),
                             core_lo=int(core.min()) if len(core) else -1,
                             core_hi=int(core.max()) if len(core) else -1))

        # compare against the saved preview at 140
        mc.setAttr(CHILD + ".rotateZ", 140.0)
        mc.refresh(force=True)
        pv = read(prev)
        print("\nagainst saved preview at 140: |p_out - preview| max %.4f"
              % np.linalg.norm(p_out - pv, axis=1).max())

        print("\nSUMMARY")
        print("  core rings      %d..%d" % (rows[0]["core_lo"], rows[0]["core_hi"]))
        print("  core verts      %d   blend rings %d"
              % (rows[0]["n_core"] * SIDES, rows[0]["n_blend"]))
        print("  vs star max     %.4f" % max(r["e_vs"] for r in rows))
        print("  core err max    %.2e" % max(r["e_core"] for r in rows))
        print("  blend err max   %.4f" % max(r["e_blend"] for r in rows))
        print("  rest err max    %.2e" % max(r["e_rest"] for r in rows))
        print("  core dc max     %.4f" % max(r["core_dc"] for r in rows))
        print("  all dc max      %.4f" % max(r["all_dc"] for r in rows))
        print("  baseline recon  %.2e" % max(r["base"] for r in rows))
        print("  capped verts    %d..%d"
              % (min(r["capped"] for r in rows),
                 max(r["capped"] for r in rows)))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

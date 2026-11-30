# -*- coding: utf-8 -*-
r"""How close can a centre-only solve get to the preview, restricted to rings
where the centre response is actually strong?

Sweep the stiffness threshold: only rings with sv >= threshold are solved
directly, everything else keeps algorithm 5. Report the resulting distance to
the preview, the travel, and how many vertices move.

    mayapy tests/feasible_reach.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import redline_shape as rs  # noqa: E402

SCENE = r"D:\maya2024\scenes\ndj\test09.ma"
CASE = r"D:\tmp\ocd_case3.json"
SKIN = "optimizedSkinCluster1"
SIDES, RINGS = 80, 201
BUDGET = 16.0
THRESHOLDS = (0.02, 0.04, 0.06, 0.08, 0.12, 0.20)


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

        with open(CASE, encoding="utf-8") as fh:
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

        pv = read(prev)
        mc.setAttr(SKIN + ".algorithmType", 0)
        mc.refresh(force=True)
        p0 = read(src)
        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)
        a5 = read(src)

        shape = rs.RedlineShape(bind)
        aligned = shape.aligned
        ring_st = bind[aligned, 0].mean(axis=1)
        star = shape(a5, p0, 140.0)

        cols = []
        for a in range(3):
            off = np.zeros((n, 3))
            off[:, a] = 1.0
            cols.append(inject(off) - p0)
        A = np.stack(cols, axis=2)

        sv = np.zeros(n)
        for i in range(n):
            sv[i] = np.linalg.svd(np.asarray(A[i], float),
                                  compute_uv=False)[0]
        ring_sv = np.array([sv[aligned[k]].min() for k in range(RINGS)])
        ring_sv_max = np.array([sv[aligned[k]].max() for k in range(RINGS)])

        dc_a5 = pinv_apply(A, a5 - p0)
        dc_st = pinv_apply(A, star - p0)

        print("reference distances at 140 deg")
        print("  |star - preview| max %.5f"
              % np.linalg.norm(star - pv, axis=1).max())
        print("  |alg5 - preview| max %.5f"
              % np.linalg.norm(a5 - pv, axis=1).max())
        print()
        print("%6s %10s %10s %10s %10s %8s %8s"
              % ("thresh", "vs_prev", "vs_star", "dc_max", "dc_p95",
                 "rings", "verts"))
        for th in THRESHOLDS:
            sel_rings = np.nonzero(ring_sv_max >= th)[0]
            sel = np.concatenate([np.arange(k * SIDES, (k + 1) * SIDES)
                                  for k in sel_rings])
            dc = dc_a5.copy()
            use = pinv_apply(A, star - p0, idx=sel)
            dc[sel] = use[sel]
            mag = np.linalg.norm(dc, axis=1)
            over = mag > BUDGET
            if over.any():
                dc[over] *= (BUDGET / mag[over])[:, None]
            mag = np.linalg.norm(dc, axis=1)
            p_out = inject(dc)
            print("%6.2f %10.4f %10.4f %10.4f %10.4f %8d %8d"
                  % (th, np.linalg.norm(p_out - pv, axis=1).max(),
                     np.linalg.norm(p_out - star, axis=1).max(),
                     mag.max(), np.percentile(mag, 95),
                     len(sel_rings), len(sel)))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
r"""Map the region that actually needs to change, and the travel it costs.

For every ring: how far the shape target moves from alg5, the max |dc| needed
to get there, and the weakest singular value in that ring. This decides how the
core has to be defined.

    mayapy tests/region_map.py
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


def pinv_apply(A, vec, idx=None, sv_min=None):
    n = len(vec)
    dc = np.zeros((n, 3))
    sv = np.zeros(n)
    sel = np.arange(n) if idx is None else np.asarray(idx)
    for i in sel:
        Ai = np.asarray(A[i], float)
        U, S, Vt = np.linalg.svd(Ai)
        sv[i] = S[0]
        Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
        dc[i] = (Vt.T @ np.diag(Sinv) @ U.T) @ vec[i]
    return dc, sv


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

        mc.setAttr(SKIN + ".algorithmType", 0)
        mc.refresh(force=True)
        p0 = read(src)
        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)
        p_alg5 = read(src)

        shape = rs.RedlineShape(bind)
        aligned = shape.aligned
        ring_st = bind[aligned, 0].mean(axis=1)
        star = shape(p_alg5, p0, 140.0)

        cols = []
        for a in range(3):
            off = np.zeros((n, 3))
            off[:, a] = 1.0
            cols.append(inject(off) - p0)
        A = np.stack(cols, axis=2)

        dc_star, sv = pinv_apply(A, star - p0)
        mag = np.linalg.norm(dc_star, axis=1)
        move = np.linalg.norm(star - p_alg5, axis=1)

        print("%5s %9s %10s %11s %11s %11s %8s"
              % ("ring", "station", "move_max", "dc_max", "dc_p95",
                 "sv_min", "over16"))
        for k in range(55, 146):
            ids = aligned[k]
            print("%5d %9.3f %10.5f %11.4f %11.4f %11.6f %8d"
                  % (k, ring_st[k], move[ids].max(), mag[ids].max(),
                     np.percentile(mag[ids], 95), sv[ids].min(),
                     int((mag[ids] > BUDGET).sum())))

        big = move > 1e-4
        rings = np.array([k for k in range(RINGS) if big[aligned[k]].any()])
        print("\nmove>1e-4 rings %d..%d  (station %+.2f..%+.2f)"
              % (rings.min(), rings.max(), ring_st[rings].min(),
                 ring_st[rings].max()))
        ok = mag <= BUDGET
        rings_ok = np.array([k for k in range(RINGS)
                             if mag[aligned[k]].max() <= BUDGET])
        print("rings with dc<=16: %d..%d  (but sparse)" % (rings_ok.min(),
                                                           rings_ok.max()))
        print("\nstations where dc still <=16 while move>1e-4:")
        for k in range(RINGS):
            ids = aligned[k]
            if move[ids].max() > 1e-4 and mag[ids].max() <= BUDGET:
                pass
        # per-ring verdict
        print("\n%5s %9s %10s %10s" % ("ring", "station", "move_max", "feasible"))
        for k in range(55, 146, 2):
            ids = aligned[k]
            print("%5d %9.3f %10.5f %10s"
                  % (k, ring_st[k], move[ids].max(),
                     "yes" if mag[ids].max() <= BUDGET else "NO %.0f"
                     % mag[ids].max()))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

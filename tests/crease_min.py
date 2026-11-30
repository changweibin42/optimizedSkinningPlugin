# -*- coding: utf-8 -*-
r"""Minimal test: can nearby mixed-weight rings round off the station-0 crease
without moving the single-bone segment?

Measured on the algorithm 5 output, the crease is a single-ring kink at ring 100,
station 0.00, where the meridian turn jumps to 141 degrees while its neighbours
sit between 2.8 and 6.4. Every edge around it keeps its length, so this is a
direction jump rather than a collapse. Station 0 is also the strongest place to
move a centre: |A| is 0.93 there against a typical 0.068, and the travel needed
to shift the target is about 1.5.

Instead of reproducing a target mesh, this solves for centres that make the
meridian turn smooth, using the final edge form

    e_ij = (p_j0 - p_i0) + A_j dc_j - A_i dc_i

over a small band of rings around the joint, under a total travel budget.

    mayapy tests/crease_min.py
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
CHILD = "L_Ankle_jnt"
SIDES, RINGS = 80, 201
BUDGET = 16.0
BAND = 4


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


def turn_at(P, aligned, k, col):
    """Turn at ring k for one column, using rings k-1, k, k+1."""
    a = P[aligned[k - 1, col], :2]
    b = P[aligned[k, col], :2]
    c = P[aligned[k + 1, col], :2]
    return turn_of(a, b, c)


def turn_of(a, b, c):
    u = b - a
    v = c - b
    cr = u[0] * v[1] - u[1] * v[0]
    dt = u[0] * v[0] + u[1] * v[1]
    return np.degrees(np.arctan2(cr, dt))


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

        shape = rs.RedlineShape(bind)
        aligned = shape.aligned
        ring_st = bind[aligned, 0].mean(axis=1)

        mid = int(np.argmin(np.abs(ring_st)))
        band = np.arange(mid - BAND, mid + BAND + 1)
        # vertex ids must come from aligned, not from k*SIDES: the mesh is not
        # laid out as contiguous 80-point rings
        band_v = aligned[band].ravel()
        print("band rings %d..%d (station %+.2f..%+.2f)  %d verts"
              % (band.min(), band.max(), ring_st[band.min()],
                 ring_st[band.max()], len(band_v)))

        for ang in (118.0, 130.0, 140.0, 147.0):
            mc.setAttr(CHILD + ".rotateZ", ang)
            mc.refresh(force=True)
            mc.setAttr(SKIN + ".algorithmType", 0)
            mc.refresh(force=True)
            p0 = read(src)
            mc.setAttr(SKIN + ".algorithmType", 5)
            mc.refresh(force=True)
            p5 = read(src)

            cols = []
            for a in range(3):
                off = np.zeros((n, 3))
                off[:, a] = 1.0
                cols.append(inject(off) - p0)
            A = np.stack(cols, axis=2)

            turn5 = np.array([turn_at(p5, aligned, mid, c)
                              for c in range(SIDES)])
            nb = np.r_[np.arange(mid - BAND, mid),
                       np.arange(mid + 1, mid + BAND + 1)]
            goal = float(np.median([np.median(
                [turn_at(p5, aligned, k, c) for c in range(SIDES)]) for k in nb]))
            print("\nangle %.0f: turn at mid %.2f (median of %d cols)  "
                  "neighbour median %.2f"
                  % (ang, np.median(turn5), SIDES, goal))

            dc = np.zeros((n, 3))
            cur = p5
            for it in range(10):
                turn_c = np.array([turn_at(cur, aligned, mid, c)
                                   for c in range(SIDES)])
                d_mid = np.zeros((n, 3))
                for c in range(SIDES):
                    a_ = cur[aligned[mid - 1, c], :2]
                    b_ = cur[aligned[mid, c], :2]
                    c_ = cur[aligned[mid + 1, c], :2]
                    u = b_ - a_
                    v = c_ - b_
                    nrm = np.linalg.norm(v)
                    if nrm < 1e-9:
                        continue
                    base = np.arctan2(u[0] * v[1] - u[1] * v[0],
                                      u[0] * v[0] + u[1] * v[1])
                    th = base - np.radians(goal - turn_c[c]) * 0.5
                    tgt = np.array([np.linalg.norm(u) * np.cos(th),
                                    np.linalg.norm(u) * np.sin(th)])
                    d_mid[aligned[mid, c], :2] = tgt - v
                if it == 0:
                    print("   [dbg] |d_mid| max %.6f  nonzero %d"
                          % (np.linalg.norm(d_mid, axis=1).max(),
                             int((np.linalg.norm(d_mid, axis=1) > 1e-9).sum())))
                dc_part = pinv_apply(A, d_mid, idx=band_v)
                if it == 0:
                    print("   [dbg] |dc_part| max %.6f"
                          % np.linalg.norm(dc_part, axis=1).max())
                dc = dc + dc_part
                mag = np.linalg.norm(dc, axis=1)
                over = mag > BUDGET
                if over.any():
                    dc[over] *= (BUDGET / mag[over])[:, None]
                cur = inject(dc)

            turn_f = np.array([turn_at(cur, aligned, mid, c)
                               for c in range(SIDES)])
            mag = np.linalg.norm(dc, axis=1)
            print("   after: median turn %.2f  max|turn| %.2f  "
                  "dc band max %.4f  all max %.4f"
                  % (np.median(turn_f), np.abs(turn_f).max(),
                     mag[band_v].max(), mag.max()))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
r"""Seven-pose sweep with the corrected window grouping.

Window definition is shared with RedlineShape (aligned rings by station).
Reports core / joint / rest separately.

    mayapy tests/redline_sweep2.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import redline_shape as rs  # noqa: E402

SCENE = r"D:\maya2024\scenes\ndj\test09.ma"
CASE = Path(r"D:\tmp\ocd_case3.json")
SKIN = "optimizedSkinCluster1"
CHILD = "L_Ankle_jnt"
SIDES, RINGS = 80, 201
BUDGET = 16.0
ANGLES = (118.0, 120.0, 125.0, 130.0, 135.0, 140.0, 147.0)


def pinv_apply(A, vec):
    dc = np.zeros((len(vec), 3))
    for i in range(len(vec)):
        Ai = np.asarray(A[i], float)
        U, S, Vt = np.linalg.svd(Ai)
        Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
        dc[i] = (Vt.T @ np.diag(Sinv) @ U.T) @ vec[i]
    return dc


def ring_turn_edge(P, aligned, rings, col=0):
    """Tile geometry of one meridian column over the given rings."""
    Q = P[aligned[rings]][:, col, :2]
    u = Q[1:-1] - Q[:-2]
    v = Q[2:] - Q[1:-1]
    cr = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    dt = u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1]
    turn = np.degrees(np.arctan2(cr, dt))
    el = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    return turn, el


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

        core_rings = np.nonzero((ring_st >= -1.92) & (ring_st <= -0.24))[0]
        core = aligned[core_rings].ravel()
        lo, hi = int(core_rings.min()), int(core_rings.max())
        head_rings = np.arange(max(0, lo - 2), lo)
        tail_rings = np.arange(hi + 1, min(RINGS, hi + 3))
        joint_rings = np.r_[head_rings, tail_rings]
        joint = aligned[joint_rings].ravel()
        rest = np.setdiff1d(np.arange(n), np.r_[core, joint])
        print("groups: core %d  joint %d  rest %d" % (len(core), len(joint), len(rest)))

        # boundary band rings, both sides, for tile geometry
        band_rings = np.arange(max(0, lo - 4), min(RINGS, hi + 5))

        print("\n%7s %10s %10s %10s %10s %10s %10s %9s %9s"
              % ("angle", "core_err", "joint_err", "rest_err",
                 "core_dc", "joint_dc", "rest_dc", "turn_max", "edge_min"))
        rows = []
        for ang in ANGLES:
            mc.setAttr(CHILD + ".rotateZ", ang)
            mc.refresh(force=True)
            mc.setAttr(SKIN + ".algorithmType", 5)
            mc.refresh(force=True)
            alg5 = read(src)
            p0 = inject(np.zeros((n, 3)))
            star = shape(alg5, p0, ang)

            cols = []
            for a in range(3):
                off = np.zeros((n, 3))
                off[:, a] = 1.0
                cols.append(inject(off) - p0)
            A = np.stack(cols, axis=2)

            dc = pinv_apply(A, star - p0)
            p_inj = inject(dc)

            err = np.linalg.norm(p_inj - star, axis=1)
            mag = np.linalg.norm(dc, axis=1)

            turn, el = ring_turn_edge(p_inj, aligned, band_rings)
            tmax = float(np.abs(turn).max())
            elnz = el[el > 1e-9]
            emin = float(elnz.min()) if len(elnz) else 0.0

            # same for plain alg5 as a reference
            turn5, el5 = ring_turn_edge(alg5, aligned, band_rings)
            tmax5 = float(np.abs(turn5).max())
            el5nz = el5[el5 > 1e-9]
            emin5 = float(el5nz.min()) if len(el5nz) else 0.0

            print("%7.1f %10.2e %10.2e %10.2e %10.4f %10.4f %10.4f %9.2f %9.5f"
                  % (ang, err[core].max(), err[joint].max(), err[rest].max(),
                     mag[core].max(), mag[joint].max(), mag[rest].max(),
                     tmax, emin))
            rows.append(dict(ang=ang, tmax=tmax, emin=emin,
                             tmax5=tmax5, emin5=emin5,
                             dc_core=float(mag[core].max()),
                             dc_joint=float(mag[joint].max())))

        print("\nboundary band comparison (injected vs plain alg5)")
        print("%7s %12s %12s %12s %12s"
              % ("angle", "turn_inj", "turn_alg5", "edge_inj", "edge_alg5"))
        for r in rows:
            print("%7.1f %12.2f %12.2f %12.5f %12.5f"
                  % (r["ang"], r["tmax"], r["tmax5"], r["emin"], r["emin5"]))

        print("\nSUMMARY")
        print("  core dc max  %.4f   joint dc max %.4f"
              % (max(r["dc_core"] for r in rows),
                 max(r["dc_joint"] for r in rows)))
        print("  both within budget %.0f: %s"
              % (BUDGET, max(max(r["dc_core"], r["dc_joint"]) for r in rows) <= BUDGET))
        print("  worst turn injected %.2f  vs alg5 %.2f"
              % (max(r["tmax"] for r in rows), max(r["tmax5"] for r in rows)))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

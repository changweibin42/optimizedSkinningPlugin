# -*- coding: utf-8 -*-
r"""Locate the current crease on the algorithm 5 output.

For every meridian column (80 of them) measure the turn angle and edge length
per ring. The crease is where the turn peaks. Report the peak location, its
height, and how it spreads across columns, so the region to fix is chosen from
measurement rather than assumption.

    mayapy tests/crease_locate.py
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
ANGLES = (118.0, 130.0, 140.0, 147.0)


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

        shape = rs.RedlineShape(bind)
        aligned = shape.aligned
        ring_st = bind[aligned, 0].mean(axis=1)

        def analyse(P):
            """turn and edge per (ring, column) in the XY bend plane."""
            Q = P[aligned]                      # (R, 80, 3)
            Q2 = Q[:, :, :2]
            u = Q2[1:-1] - Q2[:-2]             # (R-2, 80, 2)
            v = Q2[2:] - Q2[1:-1]
            cr = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
            dt = u[..., 0] * v[..., 0] + u[..., 1] * v[..., 1]
            turn = np.degrees(np.arctan2(cr, dt))
            el = np.linalg.norm(np.diff(Q2, axis=0), axis=2)
            return turn, el

        for ang in ANGLES:
            mc.setAttr(CHILD + ".rotateZ", ang)
            mc.refresh(force=True)
            mc.setAttr(SKIN + ".algorithmType", 5)
            mc.refresh(force=True)
            P = read(src)
            turn, el = analyse(P)
            at = np.abs(turn)
            # turn[j] belongs to station of ring j+1
            print("\n" + "=" * 72)
            print("angle %.0f   max|turn| %.2f deg" % (ang, at.max()))
            # top peaks
            flat = np.dstack(np.unravel_index(np.argsort(-at, axis=None)[:6],
                                              at.shape))[0]
            for (rj, col) in flat:
                print("   peak ring %3d (station %+.2f) col %2d  turn %+7.2f"
                      "  edge_in %.5f edge_out %.5f"
                      % (rj + 1, ring_st[rj + 1], col, turn[rj, col],
                         el[rj, col], el[rj + 1, col]))
            # per-ring: max turn across columns, around the joint
            print("   ring  station   max|turn|  med|turn|  min_edge")
            for k in range(78, 104, 2):
                print("   %4d %+8.2f %10.2f %10.2f %9.5f"
                      % (k, ring_st[k], at[k - 1].max(),
                         np.median(at[k - 1]), el[k - 1].min()))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

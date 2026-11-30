# -*- coding: utf-8 -*-
r"""Where exactly does the shape target differ from alg5?

Per ring, report the change magnitude and its direction in the bend plane, and
the ring's weight mix (how strongly it responds). This separates "needs a small
push on a stiff ring" from "needs a large push on a floppy ring".

    mayapy tests/where_change.py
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

        nb = len(case["bones"])
        W = np.zeros((n, nb))
        for i, entry in enumerate(case["weightsSparse"]):
            for bidx, w in entry.items():
                k = int(bidx)
                if 0 <= k < nb:
                    W[i, k] = float(w)
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)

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
            sv[i] = np.linalg.svd(np.asarray(A[i], float), compute_uv=False)[0]

        d = star - a5
        print("%5s %9s %9s %9s %9s %9s %9s %9s"
              % ("ring", "station", "|d|max", "|d|mean", "dx", "dy",
                 "sv_min", "w0_med"))
        for k in range(56, 145, 2):
            ids = aligned[k]
            dm = d[ids]
            dx = dm[np.argmax(np.linalg.norm(dm, axis=1)), 0]
            dy = dm[np.argmax(np.linalg.norm(dm, axis=1)), 1]
            print("%5d %9.3f %9.5f %9.5f %+9.5f %+9.5f %9.5f %9.4f"
                  % (k, ring_st[k], np.linalg.norm(dm, axis=1).max(),
                     np.linalg.norm(dm, axis=1).mean(), dx, dy,
                     sv[ids].min(), np.median(W[ids, 0])))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
r"""Align the same meridian column across alg5, preview and the iteration.

Checks, in this order, so a one-slot misalignment cannot pass silently:
  1. each row's station, and that a row really holds 80 vertices
  2. that the three vertices used per column are connected by actual mesh edges
  3. the columns where alg5 reaches its turn peak, and the turn profile there

Then, along one common column, for rings 98..102, print the three vertex ids,
the signed turn, the in and out edge lengths, and the signed projection of each
edge against the preview's corresponding edge.

    mayapy tests/align_column.py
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
ANG = 140.0


def signed_turn(a, b, c):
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
        faces = np.asarray(case["mesh"]["faces"], int)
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

        # ---- edge set from the face list ----
        edges = set()
        for f in faces:
            for i in range(len(f)):
                a, b = int(f[i]), int(f[(i + 1) % len(f)])
                edges.add((min(a, b), max(a, b)))
        print("faces %s  unique edges %d" % (faces.shape, len(edges)))

        shape = rs.RedlineShape(bind)
        aligned = shape.aligned
        ring_st = bind[aligned, 0].mean(axis=1)

        # ---- 1. rows and stations ----
        print("\n[1] row check")
        print("    row lengths all 80: %s"
              % all(len(aligned[k]) == SIDES for k in range(RINGS)))
        print("    station monotonic decreasing: %s"
              % bool(np.all(np.diff(ring_st) < 0)))
        print("    station span %.3f .. %.3f   unique rows %d"
              % (ring_st.min(), ring_st.max(),
                 len(np.unique(np.round(ring_st, 6)))))
        print("    ring 98..102 stations: %s"
              % np.array2string(ring_st[98:103], precision=2))

        # ---- 2. vertex connectivity along columns ----
        mid = int(np.argmin(np.abs(ring_st)))
        bad_cols = []
        for c in range(SIDES):
            for k in (mid - 1, mid):
                a, b = aligned[k, c], aligned[k + 1, c]
                if (min(a, b), max(a, b)) not in edges:
                    bad_cols.append((k, c))
        print("\n[2] column connectivity around ring %d" % mid)
        print("    pairs checked %d   missing edges %d"
              % (2 * SIDES, len(bad_cols)))
        if bad_cols:
            print("    first offenders: %s" % bad_cols[:6])
            # try shifting the reference row by one to explain it
            ref = bind[aligned[mid], 1:3]
            for k in range(1, SIDES):
                got = np.sum((np.roll(ref, k, axis=0) - ref) ** 2)
                if got < 1e-9:
                    print("    duplicate radial position at shift %d "
                          "(arc-length rows, not angle rows)" % k)
                    break

        # ---- 3. poses ----
        mc.setAttr(CHILD + ".rotateZ", ANG)
        mc.refresh(force=True)
        mc.setAttr(SKIN + ".algorithmType", 0)
        mc.refresh(force=True)
        p0 = read(src)
        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)
        p5 = read(src)
        pv = read(prev)

        turn5 = np.array([signed_turn(p5[aligned[mid - 1, c], :2],
                                      p5[aligned[mid, c], :2],
                                      p5[aligned[mid + 1, c], :2])
                          for c in range(SIDES)])
        turnv = np.array([signed_turn(pv[aligned[mid - 1, c], :2],
                                      pv[aligned[mid, c], :2],
                                      pv[aligned[mid + 1, c], :2])
                          for c in range(SIDES)])
        turn0 = np.array([signed_turn(p0[aligned[mid - 1, c], :2],
                                      p0[aligned[mid, c], :2],
                                      p0[aligned[mid + 1, c], :2])
                          for c in range(SIDES)])

        peak = int(np.argmax(np.abs(turn5)))
        print("\n[3] turn at ring %d (station %+.3f), angle %.0f"
              % (mid, ring_st[mid], ANG))
        print("    alg5  : median %+8.2f  max %+8.2f (col %d)  min %+8.2f"
              % (np.median(turn5), turn5[peak], peak, turn5.min()))
        print("    prev  : median %+8.2f  max %+8.2f (col %d)  min %+8.2f"
              % (np.median(turnv), turnv[np.argmax(np.abs(turnv))],
                 int(np.argmax(np.abs(turnv))), turnv.min()))
        print("    alg0  : median %+8.2f  max %+8.2f (col %d)  min %+8.2f"
              % (np.median(turn0), turn0[np.argmax(np.abs(turn0))],
                 int(np.argmax(np.abs(turn0))), turn0.min()))

        # per-ring median and max for the three versions
        print("\n    ring  station   alg5_med  alg5_max   prev_med  prev_max"
              "   alg0_med  alg0_max")
        for k in range(mid - 4, mid + 5):
            t5 = np.array([signed_turn(p5[aligned[k - 1, c], :2],
                                       p5[aligned[k, c], :2],
                                       p5[aligned[k + 1, c], :2])
                           for c in range(SIDES)])
            tv = np.array([signed_turn(pv[aligned[k - 1, c], :2],
                                       pv[aligned[k, c], :2],
                                       pv[aligned[k + 1, c], :2])
                           for c in range(SIDES)])
            t0 = np.array([signed_turn(p0[aligned[k - 1, c], :2],
                                       p0[aligned[k, c], :2],
                                       p0[aligned[k + 1, c], :2])
                           for c in range(SIDES)])
            print("    %4d %+8.2f %9.2f %9.2f %10.2f %9.2f %10.2f %9.2f"
                  % (k, ring_st[k], np.median(t5), np.abs(t5).max(),
                     np.median(tv), np.abs(tv).max(),
                     np.median(t0), np.abs(t0).max()))

        # ---- 4. one column in detail ----
        c = peak
        print("\n[4] col %d (the alg5 peak), rings %d..%d"
              % (c, mid - 2, mid + 2))
        print("    %4s %9s %8s %10s %10s %10s %10s %10s"
              % ("ring", "station", "id", "turn_alg5", "turn_prev",
                 "in_alg5", "in_prev", "out_alg5"))
        for k in range(mid - 2, mid + 3):
            ids = (aligned[k - 1, c], aligned[k, c], aligned[k + 1, c])
            t5 = signed_turn(p5[ids[0], :2], p5[ids[1], :2], p5[ids[2], :2])
            tv = signed_turn(pv[ids[0], :2], pv[ids[1], :2], pv[ids[2], :2])
            i5 = np.linalg.norm(p5[ids[1], :2] - p5[ids[0], :2])
            iv = np.linalg.norm(pv[ids[1], :2] - pv[ids[0], :2])
            o5 = np.linalg.norm(p5[ids[2], :2] - p5[ids[1], :2])
            print("    %4d %+9.3f %8d %10.2f %10.2f %10.5f %10.5f %10.5f"
                  % (k, ring_st[k], ids[1], t5, tv, i5, iv, o5))

        # signed projection of each edge against the preview's same edge
        print("\n    signed projection onto the preview edge direction")
        print("    %4s %9s %10s %10s %10s %10s"
              % ("ring", "station", "in_proj", "in_len", "out_proj", "out_len"))
        for k in range(mid - 2, mid + 3):
            ids = (aligned[k - 1, c], aligned[k, c], aligned[k + 1, c])
            e_in5 = p5[ids[1], :2] - p5[ids[0], :2]
            e_inv = pv[ids[1], :2] - pv[ids[0], :2]
            e_o5 = p5[ids[2], :2] - p5[ids[1], :2]
            e_ov = pv[ids[2], :2] - pv[ids[1], :2]
            u_in = e_inv / max(np.linalg.norm(e_inv), 1e-12)
            u_o = e_ov / max(np.linalg.norm(e_ov), 1e-12)
            print("    %4d %+9.3f %10.5f %10.5f %10.5f %10.5f"
                  % (k, ring_st[k], float(e_in5 @ u_in),
                     float(np.linalg.norm(e_in5)),
                     float(e_o5 @ u_o), float(np.linalg.norm(e_o5))))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

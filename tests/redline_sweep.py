# -*- coding: utf-8 -*-
r"""Sweep across poses: can the redline shape be reproduced by CoR centres?

Per pose:
  1. set pose
  2. original = automatic algorithm 5 output
  3. p0       = zero-offset algorithm 8 output (= base CoR)
  4. p_star   = RedlineShape(original, p0, bend)   (close_gap off by default)
  5. measure A_Maya (zero offset + three unit axis offsets)
  6. dc = A_Maya^+ (p_star - p0), inject via corFitOffsets, read Maya output

    mayapy tests/redline_sweep.py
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
    res = np.zeros(len(vec))
    for i in range(len(vec)):
        Ai = np.asarray(A[i], float)
        U, S, Vt = np.linalg.svd(Ai)
        Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
        dc[i] = (Vt.T @ np.diag(Sinv) @ U.T) @ vec[i]
        res[i] = np.linalg.norm(vec[i] - Ai @ dc[i])
    return dc, res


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

        def shape_of(name):
            if mc.nodeType(name) == "mesh":
                return name
            sh = mc.listRelatives(name, shapes=True, noIntermediate=True,
                                  fullPath=True, type="mesh") or []
            return sh[0] if sh else None

        src = shape_of("pCylinderTarget")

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

        # ring indexing
        ring_ids = np.array([
            (lambda seg: seg[int(np.argmax(bind[seg, 1]))])(
                np.arange(r * SIDES, (r + 1) * SIDES))
            for r in range(RINGS)])
        ring_st = bind[ring_ids, 0]
        win = (ring_st >= -1.92) & (ring_st <= -0.24)
        wi_rings = np.nonzero(win)[0]
        lo_i, hi_i = int(wi_rings.min()), int(wi_rings.max())
        ext = np.zeros(RINGS, bool)
        ext[max(0, lo_i - 2):min(RINGS, hi_i + 3)] = True
        # 窗口/接头按【顶点 ID】收集，不是按环序数
        def verts_of(ring_mask):
            ks = np.nonzero(ring_mask)[0]
            if len(ks) == 0:
                return np.zeros(0, int)
            return np.concatenate([np.arange(k * SIDES, (k + 1) * SIDES)
                                   for k in ks])
        wi = verts_of(win)
        ei = verts_of(ext & ~win)
        print("window verts %d  joint verts %d" % (len(wi), len(ei)))

        shape = rs.RedlineShape(bind)

        # baseline check at 140
        mc.setAttr(CHILD + ".rotateZ", 140.0)
        mc.refresh(force=True)
        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)
        orig_b = read(src)
        p0_b = inject(np.zeros((n, 3)))
        star_b = shape(orig_b, p0_b, 140.0)
        prev_mesh = shape_of("case3LiveOutlinePreview1")
        if prev_mesh:
            ui = read(prev_mesh)
            dbase = float(np.linalg.norm(star_b - ui, axis=1).max())
            print("BASELINE 140 deg: max diff vs saved preview = %.4e" % dbase)
            if dbase > 1e-4:
                print("  ** baseline failed, later rows are not trustworthy **")
        print()

        header = ("%7s %10s %10s %10s %10s %8s %9s %10s"
                  % ("angle", "win_max", "joint_max", "all_max",
                     "dc_win", "worst_id", "turn_max", "edge_min"))
        print(header)
        rows = []
        prev_dc = prev_inj = None
        for ang in ANGLES:
            mc.setAttr(CHILD + ".rotateZ", ang)
            mc.refresh(force=True)

            mc.setAttr(SKIN + ".algorithmType", 5)
            mc.refresh(force=True)
            orig = read(src)
            p0 = inject(np.zeros((n, 3)))
            star = shape(orig, p0, ang)

            cols = []
            for axis in range(3):
                off = np.zeros((n, 3))
                off[:, axis] = 1.0
                cols.append(inject(off) - p0)
            A_maya = np.stack(cols, axis=2)

            target = star - p0
            dc, res = pinv_apply(A_maya, target)

            if ang == ANGLES[0]:
                print("  [check] |target| max %.5f | A_norm mean %.5f | "
                      "|dc| max %.5f | dc nonzero %d"
                      % (np.linalg.norm(target, axis=1).max(),
                         float(np.linalg.norm(A_maya, axis=(1, 2)).mean()),
                         float(np.linalg.norm(dc, axis=1).max()),
                         int((np.linalg.norm(dc, axis=1) > 1e-9).sum())))

            p_inj = inject(dc)

            err = np.linalg.norm(p_inj - star, axis=1)
            mag = np.linalg.norm(dc, axis=1)

            Q = p_inj[ring_ids]
            u = Q[1:-1] - Q[:-2]
            v = Q[2:] - Q[1:-1]
            cr = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            dt = u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1]
            turn = np.abs(np.degrees(np.arctan2(cr, dt)))
            el = np.linalg.norm(np.diff(Q, axis=0), axis=1)
            near = np.nonzero(ext[1:-1])[0]
            tmax = float(turn[near].max()) if len(near) else 0.0
            cand = el[near]
            elm = float(cand[cand > 1e-9].min()) if len(cand) else 0.0

            worst = int(wi[np.argmax(mag[wi])])
            print("%7.1f %10.6f %10.6f %10.6f %10.4f %8d %9.2f %10.5f"
                  % (ang, err[wi].max(),
                     err[ei].max() if len(ei) else 0.0, err.max(),
                     mag[wi].max(), worst, tmax, elm))

            row = dict(ang=ang, err_win=float(err[wi].max()),
                       err_joint=float(err[ei].max()) if len(ei) else 0.0,
                       err_all=float(err.max()),
                       dc_win=float(mag[wi].max()),
                       dc_all=float(mag.max()), worst=worst,
                       tmax=tmax, elm=elm, res=float(res[wi].max()))
            if prev_dc is not None:
                row["ddc"] = float(np.linalg.norm(dc - prev_dc, axis=1)[wi].max())
                row["dv"] = float(np.linalg.norm(p_inj - prev_inj, axis=1)[wi].max())
            rows.append(row)
            prev_dc, prev_inj = dc, p_inj

        print("\nframe-to-frame change inside the window")
        print("%16s %14s %14s" % ("range", "dc_jump", "vertex_jump"))
        for k in range(1, len(rows)):
            print("%16s %14.4f %14.5f"
                  % ("%.0f->%.0f" % (ANGLES[k - 1], ANGLES[k]),
                     rows[k].get("ddc", 0.0), rows[k].get("dv", 0.0)))

        print("\nSUMMARY")
        print("  window err max   %.6f" % max(r["err_win"] for r in rows))
        print("  joint err max    %.6f" % max(r["err_joint"] for r in rows))
        print("  all err max      %.6f" % max(r["err_all"] for r in rows))
        dw = max(r["dc_win"] for r in rows)
        print("  window dc max    %.4f  (%.1f%% of budget %.0f)"
              % (dw, 100.0 * dw / BUDGET, BUDGET))
        print("  all dc max       %.4f" % max(r["dc_all"] for r in rows))
        print("  window nullspace residual max %.4e"
              % max(r["res"] for r in rows))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

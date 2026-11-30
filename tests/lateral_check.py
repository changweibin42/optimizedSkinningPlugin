# -*- coding: utf-8 -*-
r"""Lateral check: does the circumferential cross-section stay convex?

The longitudinal solve distributes the turn across rings 98..102. This asks the
other question: after injection, does each free ring keep a monotone rotational
direction around its circumference, or does it develop a reverse bend between
the elbow pit and the side waist?

Metrics per free ring:
  - circumferential edge length min/max and their ratio
  - signed turn along the circumference (consecutive column triples); a convex
    ring keeps one sign, an S-shape flips it
  - the ring's own plane deviation

Also renders ring 100 as ASCII for alg5, preview and the injected result, with
the pit column marked.

    mayapy tests/lateral_check.py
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
ANG = 140.0
LO_RING, HI_RING = 97, 103
FREE = np.arange(98, 103)
W, H = 76, 26


def signed_turn(a, b, c):
    u = b - a
    v = c - b
    return np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0],
                                 u[0] * v[0] + u[1] * v[1]))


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

        shape = rs.RedlineShape(bind)
        aligned = shape.aligned
        ring_st = bind[aligned, 0].mean(axis=1)
        mid = int(np.argmin(np.abs(ring_st)))

        mc.setAttr(CHILD + ".rotateZ", ANG)
        mc.refresh(force=True)
        mc.setAttr(SKIN + ".algorithmType", 0)
        mc.refresh(force=True)
        p0 = read(src)
        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)
        p5 = read(src)
        pv = read(prev)

        cols = []
        for a in range(3):
            off = np.zeros((n, 3))
            off[:, a] = 1.0
            cols.append(inject(off) - p0)
        A = np.stack(cols, axis=2)
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
        Apinv = np.einsum("nji,nj,nkj->nik", Vt, Sinv, U)
        dc_alg5 = np.einsum("nij,nj->ni", Apinv, p5 - p0)

        free_ids = aligned[FREE].ravel()
        nf = len(free_ids)
        idx_of = {int(v): i for i, v in enumerate(free_ids)}
        rows, rhs = [], []
        for c in range(SIDES):
            ids = [int(aligned[k, c]) for k in range(LO_RING, HI_RING + 1)]
            tgt = [pv[ids[k + 1], :2] - pv[ids[k], :2]
                   for k in range(len(ids) - 1)]
            for k in range(len(ids) - 1):
                vi, vj = ids[k], ids[k + 1]
                base = (p0[vj, :2] - p0[vi, :2]).astype(float)
                if vj not in idx_of:
                    base = base + A[vj, :2, :] @ dc_alg5[vj]
                if vi not in idx_of:
                    base = base - A[vi, :2, :] @ dc_alg5[vi]
                for dim in range(2):
                    row = np.zeros(3 * nf)
                    if vj in idx_of:
                        j = idx_of[vj]
                        row[3 * j:3 * j + 3] += A[vj, dim, :]
                    if vi in idx_of:
                        i2 = idx_of[vi]
                        row[3 * i2:3 * i2 + 3] -= A[vi, dim, :]
                    rows.append(row)
                    rhs.append(tgt[k][dim] - base[dim])
        M = np.array(rows)
        b = np.array(rhs)
        sol = np.linalg.solve(M.T @ M + 1e-3 * np.eye(3 * nf), M.T @ b)
        dc = dc_alg5.copy()
        for vid, i in idx_of.items():
            dc[vid] = sol[3 * i:3 * i + 3]
        mag = np.linalg.norm(dc, axis=1)
        over = mag > BUDGET
        if over.any():
            dc[over] *= (BUDGET / mag[over])[:, None]
        p_out = inject(dc)

        # ---- circumferential metrics ----
        print("circumferential edge length around each ring (XY, closed loop)")
        print("%5s %9s %10s %10s %10s %10s %10s %10s"
              % ("ring", "station", "len5_min", "len5_max", "len5_ratio",
                 "len_min", "len_max", "len_ratio"))
        for k in range(FREE.min() - 1, FREE.max() + 2):
            def circ(P, k):
                ids = aligned[k]
                pts = P[ids, :2]
                nxt = np.roll(pts, -1, axis=0)
                return np.linalg.norm(nxt - pts, axis=1)
            c5 = circ(p5, k)
            co = circ(p_out, k)
            print("%5d %+9.2f %10.5f %10.5f %10.3f %10.5f %10.5f %10.3f"
                  % (k, ring_st[k], c5.min(), c5.max(), c5.max() / c5.min(),
                     co.min(), co.max(), co.max() / co.min()))

        print("\ncircumferential signed turn (convex ring keeps one sign)")
        print("%5s %9s %11s %11s %11s %11s %8s"
              % ("ring", "station", "med5", "min5", "max5", "signflips5",
                 "signflips_out"))
        for k in range(FREE.min(), FREE.max() + 1):
            def turn_ring(P, k):
                pts = P[aligned[k], :2]
                m = len(pts)
                out = np.zeros(m)
                for c in range(m):
                    a = pts[(c - 1) % m]
                    b = pts[c]
                    cc = pts[(c + 1) % m]
                    out[c] = signed_turn(a, b, cc)
                return out
            t5 = turn_ring(p5, k)
            to = turn_ring(p_out, k)
            s5 = np.sign(t5)
            so = np.sign(to)
            f5 = int(np.sum(s5 != np.roll(s5, 1)))
            fo = int(np.sum(so != np.roll(so, 1)))
            print("%5d %+9.2f %11.2f %11.2f %11.2f %11d %8d"
                  % (k, ring_st[k], np.median(t5), t5.min(), t5.max(), f5, fo))

        # ---- ASCII cross-section of ring mid ----
        def draw(panels, labels):
            allpts = np.vstack(panels)
            x0, x1 = allpts[:, 0].min(), allpts[:, 0].max()
            y0, y1 = allpts[:, 1].min(), allpts[:, 1].max()
            pad = 0.03 * max(x1 - x0, y1 - y0)
            dx, dy = (x1 - x0) + 2 * pad, (y1 - y0) + 2 * pad
            out = [" "] * (W * len(panels) + 2 * (len(panels) - 1))
            grid = [[" "] * (W * len(panels) + 2 * (len(panels) - 1))
                    for _ in range(H)]
            for pi, pts in enumerate(panels):
                for p in pts:
                    cx = int((p[0] - x0 + pad) / dx * (W - 1)) + pi * (W + 2)
                    cy = int((y1 - p[1] + pad) / dy * (H - 1))
                    if 0 <= cx < len(grid[0]) and 0 <= cy < H:
                        grid[cy][cx] = labels[pi]
            return ["".join(r) for r in grid]

        print("\nring %d cross-section in XY   ( o alg5   = preview   + solved )"
              % mid)
        ring5 = p5[aligned[mid], :2]
        ringv = pv[aligned[mid], :2]
        ringo = p_out[aligned[mid], :2]
        for line in draw([ring5, ringv, ringo], ["o", "=", "+"]):
            print(line)
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

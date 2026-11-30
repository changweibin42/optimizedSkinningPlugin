# -*- coding: utf-8 -*-
r"""Fixed-end local CoR injection on one meridian column.

Anchor rings 97 and 103 at their current positions, let rings 98..102 move, and
solve for centre offsets whose final edge vectors match the preview's, under the
travel budget.

    e_ij(dc) = (p_j0 - p_i0) + A_j dc_j - A_i dc_i

Solved as a damped least-squares problem per column band, then injected and
judged only on: edge lengths tightening, neighbours taking part of the turn, and
the anchors staying put.

First checks whether the 0.024 edge length and the 146.74 turn come from the same
column before using them together.

    mayapy tests/edge_match.py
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
LO_RING, HI_RING = 97, 103        # anchors
FREE = np.arange(98, 103)         # rings allowed to move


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

        # ---- same-column check ----
        turn = np.array([signed_turn(p5[aligned[mid - 1, c], :2],
                                     p5[aligned[mid, c], :2],
                                     p5[aligned[mid + 1, c], :2])
                         for c in range(SIDES)])
        edge_len = np.array([
            np.linalg.norm(p5[aligned[mid + 1, c], :2] - p5[aligned[mid, c], :2])
            for c in range(SIDES)])
        pv_len = np.array([
            np.linalg.norm(pv[aligned[mid + 1, c], :2] - pv[aligned[mid, c], :2])
            for c in range(SIDES)])
        pk = int(np.argmax(np.abs(turn)))
        mn = int(np.argmin(pv_len))
        print("same-column check at ring %d" % mid)
        print("  turn peak  col %d  turn %+.2f  alg5 len %.5f  prev len %.5f"
              % (pk, turn[pk], edge_len[pk], pv_len[pk]))
        print("  prev shortest col %d  len %.5f  turn there %+.2f"
              % (mn, pv_len[mn], turn[mn]))
        print("  are they the same column: %s" % (pk == mn))
        print("  prev len range %.5f .. %.5f" % (pv_len.min(), pv_len.max()))
        print("  alg5 len range %.5f .. %.5f" % (edge_len.min(), edge_len.max()))

        # ---- fixed-end local solve on a chosen column ----
        for c in (pk, mid and 21):
            ids = [int(aligned[k, c]) for k in range(LO_RING, HI_RING + 1)]
            free_ids = [int(aligned[k, c]) for k in FREE]
            print("\n" + "=" * 68)
            print("column %d, rings %d..%d, anchors %d and %d"
                  % (c, LO_RING, HI_RING, ids[0], ids[-1]))

            # target edge vectors from the preview (XY)
            tgt = [pv[ids[k + 1], :2] - pv[ids[k], :2]
                   for k in range(len(ids) - 1)]
            cur = [p5[ids[k + 1], :2] - p5[ids[k], :2]
                   for k in range(len(ids) - 1)]
            print("  edge len  alg5: %s"
                  % np.array2string(np.array([np.linalg.norm(e) for e in cur]),
                                    precision=4))
            print("  edge len  prev: %s"
                  % np.array2string(np.array([np.linalg.norm(e) for e in tgt]),
                                    precision=4))

            # anchors must stay at their alg5 positions, so they carry the
            # offset that reproduces p5 from p0 rather than a zero offset
            def pinv_vec(Ai, v):
                U, S, Vt = np.linalg.svd(np.asarray(Ai, float))
                Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
                return (Vt.T @ np.diag(Sinv) @ U.T) @ v

            dc_anchor = np.zeros((n, 3))
            for vid in (ids[0], ids[-1]):
                dc_anchor[vid] = pinv_vec(A[vid], p5[vid] - p0[vid])

            # edge k connects vi=ids[k] to vj=ids[k+1]; its final vector is
            #   base_k + A_j dc_j - A_i dc_i
            # with base_k the p0 difference plus the anchored contributions.
            # Unknowns are the free vertices' offsets; anchors are constant.
            nf = len(free_ids)
            idx_of = {vid: i for i, vid in enumerate(free_ids)}
            rows, rhs = [], []
            for k in range(len(ids) - 1):
                vi, vj = ids[k], ids[k + 1]
                base = (p0[vj, :2] - p0[vi, :2]).astype(float)
                if vj not in idx_of:
                    base = base + A[vj, :2, :] @ dc_anchor[vj]
                if vi not in idx_of:
                    base = base - A[vi, :2, :] @ dc_anchor[vi]
                for dim in range(2):
                    row = np.zeros(3 * nf)
                    if vj in idx_of:
                        row[3 * idx_of[vj]:3 * idx_of[vj] + 3] += A[vj, dim, :]
                    if vi in idx_of:
                        row[3 * idx_of[vi]:3 * idx_of[vi] + 3] -= A[vi, dim, :]
                    rows.append(row)
                    rhs.append(tgt[k][dim] - base[dim])
            M = np.array(rows)
            b = np.array(rhs)
            # light damping keeps the system conditioned without biasing length
            lam = 1e-4
            sol = np.linalg.solve(M.T @ M + lam * np.eye(3 * nf), M.T @ b)
            dc = dc_anchor.copy()
            for vid, i in idx_of.items():
                dc[vid] = sol[3 * i:3 * i + 3]
            mag = np.linalg.norm(dc, axis=1)
            print("  |dc| max %.4f  (free %d verts)" % (mag.max(), nf))
            p_out = inject(dc)

            e_out = [p_out[ids[k + 1], :2] - p_out[ids[k], :2]
                     for k in range(len(ids) - 1)]
            print("  edge len  out : %s"
                  % np.array2string(np.array([np.linalg.norm(e) for e in e_out]),
                                    precision=4))
            print("  edge err vs prev (vector): %s"
                  % np.array2string(np.array([
                      np.linalg.norm(e_out[k] - tgt[k])
                      for k in range(len(tgt))]), precision=4))
            turns_out = [signed_turn(p_out[ids[k - 1], :2],
                                     p_out[ids[k], :2],
                                     p_out[ids[k + 1], :2])
                         for k in range(1, len(ids) - 1)]
            turns_5 = [signed_turn(p5[ids[k - 1], :2], p5[ids[k], :2],
                                   p5[ids[k + 1], :2])
                       for k in range(1, len(ids) - 1)]
            turns_v = [signed_turn(pv[ids[k - 1], :2], pv[ids[k], :2],
                                   pv[ids[k + 1], :2])
                       for k in range(1, len(ids) - 1)]
            print("  turn alg5: %s"
                  % np.array2string(np.array(turns_5), precision=2))
            print("  turn prev: %s"
                  % np.array2string(np.array(turns_v), precision=2))
            print("  turn out : %s"
                  % np.array2string(np.array(turns_out), precision=2))
            print("  anchor moved: %d %.2e   %d %.2e"
                  % (ids[0], np.linalg.norm(p_out[ids[0]] - p5[ids[0]]),
                     ids[-1], np.linalg.norm(p_out[ids[-1]] - p5[ids[-1]])))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

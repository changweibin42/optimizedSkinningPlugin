# -*- coding: utf-8 -*-
r"""Solve all 80 columns together for one ring band, then judge length and
width at once.

Rings 97 and 103 are anchors; rings 98..102 move. Every column contributes the
same edge-vector targets that were validated on col 39 and col 21, but now all
of them enter one linear system so the circumferential edges are shared.

Checks per column: max edge-vector error and max travel. Per column also the
closure error, since with both anchors fixed the target edge vectors must sum to
the anchors' displacement difference.

Then, on the injected mesh: longitudinal tightening, reversed edges, shortest
edge, the turn distribution, and the circumferential profile of rings 98..102
including the band just outside the anchors.

    mayapy tests/band_solve.py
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


def signed_turn(a, b, c):
    u = b - a
    v = c - b
    return np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0],
                                 u[0] * v[0] + u[1] * v[1]))


def pinv_vec(Ai, v):
    U, S, Vt = np.linalg.svd(np.asarray(Ai, float))
    Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
    return (Vt.T @ np.diag(Sinv) @ U.T) @ v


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

        # ---- unknowns: free vertices across all columns ----
        free_ids = aligned[FREE].ravel()
        nf = len(free_ids)
        idx_of = {int(v): i for i, v in enumerate(free_ids)}
        print("free vertices %d (rings %d..%d x %d cols)"
              % (nf, FREE.min(), FREE.max(), SIDES))

        # ---- base offset: everywhere outside the band must stay where alg5
        # put it, otherwise untouched rings fall back to p0 and tear the mesh.
        U, S, Vt = np.linalg.svd(A, full_matrices=False)      # batched
        Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
        Apinv = np.einsum("nji,nj,nkj->nik", Vt, Sinv, U)
        dc_alg5 = np.einsum("nij,nj->ni", Apinv, p5 - p0)
        base_err = np.linalg.norm(
            p0 + np.einsum("nij,nj->ni", A, dc_alg5) - p5, axis=1).max()
        print("base reconstruct |p0 + A dc_alg5 - p5| max %.3e" % base_err)

        # anchor offsets are just the base offset at those vertices
        dc_anchor = dc_alg5.copy()

        rows, rhs = [], []
        closure = np.zeros(SIDES)
        for c in range(SIDES):
            ids = [int(aligned[k, c]) for k in range(LO_RING, HI_RING + 1)]
            tgt = [pv[ids[k + 1], :2] - pv[ids[k], :2]
                   for k in range(len(ids) - 1)]
            # closure check
            cur_sum = sum(p5[ids[k + 1], :2] - p5[ids[k], :2]
                          for k in range(len(ids) - 1))
            tgt_sum = sum(tgt)
            anchor_disp = ((p5[ids[-1], :2] - p5[ids[0], :2]))
            closure[c] = np.linalg.norm(tgt_sum - anchor_disp)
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
                        j = idx_of[vj]
                        row[3 * j:3 * j + 3] += A[vj, dim, :]
                    if vi in idx_of:
                        i2 = idx_of[vi]
                        row[3 * i2:3 * i2 + 3] -= A[vi, dim, :]
                    rows.append(row)
                    rhs.append(tgt[k][dim] - base[dim])

        M = np.array(rows)
        b = np.array(rhs)
        print("system %s  unknown %d" % (M.shape, M.shape[1]))
        lam = 1e-3
        sol = np.linalg.solve(M.T @ M + lam * np.eye(3 * nf), M.T @ b)
        dc = dc_anchor.copy()
        for vid, i in idx_of.items():
            dc[vid] = sol[3 * i:3 * i + 3]

        mag = np.linalg.norm(dc, axis=1)
        over = mag > BUDGET
        print("|dc| max %.4f  over budget %d" % (mag.max(), int(over.sum())))
        if over.any():
            dc[over] *= (BUDGET / mag[over])[:, None]
            mag = np.linalg.norm(dc, axis=1)

        p_out = inject(dc)

        # ---- per-column errors ----
        err_col = np.zeros(SIDES)
        dc_col = np.zeros(SIDES)
        for c in range(SIDES):
            ids = [int(aligned[k, c]) for k in range(LO_RING, HI_RING + 1)]
            e = 0.0
            for k in range(len(ids) - 1):
                got = p_out[ids[k + 1], :2] - p_out[ids[k], :2]
                want = pv[ids[k + 1], :2] - pv[ids[k], :2]
                e = max(e, float(np.linalg.norm(got - want)))
            err_col[c] = e
            dc_col[c] = mag[[int(aligned[k, c]) for k in FREE]].max()

        print("\nper-column summary")
        print("  edge vector err  max %.4f  median %.4f  worst col %d"
              % (err_col.max(), np.median(err_col), int(np.argmax(err_col))))
        print("  travel           max %.4f  median %.4f  worst col %d"
              % (dc_col.max(), np.median(dc_col), int(np.argmax(dc_col))))
        print("  closure          max %.5f  median %.5f"
              % (closure.max(), np.median(closure)))
        bad = np.nonzero(err_col > 5e-3)[0]
        print("  cols above 5e-3: %s" % (bad.tolist() if len(bad) else "none"))

        # ---- longitudinal ----
        print("\nlongitudinal turn (median / max over columns)")

        def turns_of(P, k):
            return np.array([signed_turn(P[aligned[k - 1, c], :2],
                                         P[aligned[k, c], :2],
                                         P[aligned[k + 1, c], :2])
                             for c in range(SIDES)])

        def lens_of(P, k):
            return np.array([np.linalg.norm(P[aligned[k + 1, c], :2]
                                            - P[aligned[k, c], :2])
                             for c in range(SIDES)])

        print("%5s %9s %10s %10s %10s %10s %10s"
              % ("ring", "station", "turn_med5", "turn_max5", "turn_med",
                 "turn_max", "len_med"))
        for k in range(95, 106):
            t5 = turns_of(p5, k)
            to = turns_of(p_out, k)
            lo = lens_of(p_out, k)
            print("%5d %+9.2f %10.2f %10.2f %10.2f %10.2f %10.5f"
                  % (k, ring_st[k], np.median(t5), np.abs(t5).max(),
                     np.median(to), np.abs(to).max(), np.median(lo)))

        # reversed / shortest edges
        rev = []
        for k in range(LO_RING - 1, HI_RING + 1):
            for c in range(SIDES):
                a = p5[aligned[k, c], :2]
                b = p5[aligned[k + 1, c], :2]
                a2 = p_out[aligned[k, c], :2]
                b2 = p_out[aligned[k + 1, c], :2]
                if (b2 - a2) @ (b - a) < 0:
                    rev.append((k, c))
        print("\nreversed longitudinal edges (vs alg5): %d" % len(rev))
        if rev:
            print("  first: %s" % rev[:6])
        allmin = min(np.linalg.norm(p_out[aligned[k + 1, c], :2]
                                    - p_out[aligned[k, c], :2])
                     for k in range(LO_RING - 1, HI_RING + 1)
                     for c in range(SIDES))
        print("shortest longitudinal edge: %.5f" % allmin)

        # ---- lateral: circumferential profile of the free rings ----
        print("\ncircumferential profile (mean y and mean length per ring)")
        print("%5s %9s %10s %10s %10s %10s"
              % ("ring", "station", "y_med5", "y_med", "len_med5", "len_med"))
        for k in range(95, 106):
            def lat(P, k):
                a = P[aligned[k, :], :2]
                b = P[aligned[k + 1, :], :2]
                return (np.median(a[:, 1]),
                        np.median(np.linalg.norm(b - a, axis=1)))
            y5, l5 = lat(p5, k)
            yo, lo = lat(p_out, k)
            print("%5d %+9.2f %10.5f %10.5f %10.5f %10.5f"
                  % (k, ring_st[k], y5, yo, l5, lo))

        # lateral S-shape check: sign changes in the radial offset along a ring
        print("\nlateral reversal check on rings %d..%d" % (FREE.min(), FREE.max()))
        for k in FREE:
            ids = aligned[k]
            radial = bind[ids, 1]
            dy = (p_out[ids, 1] - p5[ids, 1])
            # count sign changes of dy along the ring, ignoring tiny values
            s = np.sign(dy[np.abs(dy) > 1e-4])
            changes = int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0
            print("  ring %d station %+.2f  dy range %+.4f..%+.4f  sign changes %d"
                  % (k, ring_st[k], dy.min(), dy.max(), changes))
        return 0
    finally:
        maya.standalone.uninitialize()


LOAD_START = LOAD_END = 0

if __name__ == "__main__":
    sys.exit(main())

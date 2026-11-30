# -*- coding: utf-8 -*-
r"""Single-variable control: generate edge lengths from the ratio law, keep the
validated edge directions, and solve the full band.

Target edge vector = length * unit(direction). The length comes from

    ratio(theta, d) = a(theta) + b(theta) d + c(theta) d^2
    a, b, c linear in theta

with d the bind midpoint's signed depth relative to the section neutral layer.
The direction is taken from the shape target, so any residual is attributable to
the length model rather than to the turn distribution.

Compares against using the shape target's own lengths, so the two error sources
are separated.

    mayapy tests/band_ratio.py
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
LO_RING, HI_RING = 97, 103
FREE = np.arange(98, 103)
ANGLES = (118.0, 140.0, 147.0)

# fitted coefficients as linear functions of the bend angle
# ratio = a + b d + c d^2 ; coef_i(deg) = m_i * deg + k_i
COEF = ((-0.005357, 1.0780),
        (-0.001263, 0.0836),
        (0.000715, -0.0696))


def ratio_law(deg, depth):
    a = COEF[0][0] * deg + COEF[0][1]
    b = COEF[1][0] * deg + COEF[1][1]
    c = COEF[2][0] * deg + COEF[2][1]
    return a + b * depth + c * depth * depth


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

        def ring_frame(k):
            ids = aligned[k]
            pts = bind[ids, :2]
            center = pts.mean(axis=0)
            rad = np.linalg.norm(pts - center, axis=1)
            pit_id = ids[int(np.argmax(bind[ids, 1]))]
            nrm = bind[pit_id, :2] - center
            nn = np.linalg.norm(nrm)
            return ids, center, float(rad.mean()), (nrm / nn if nn > 1e-9
                                                    else np.array([0.0, 1.0]))

        frames = {k: ring_frame(k) for k in range(LO_RING, HI_RING + 1)}

        # precompute bind length and depth per (group, column) for every
        # edge group actually used: k from LO_RING to HI_RING-1 (six groups)
        pre = {}
        for k in range(LO_RING, HI_RING):
            ids0, c0, r0, nrm = frames[k]
            ids1, c1, r1, _ = frames[k + 1]
            ctr = 0.5 * (c0 + c1)
            rad = 0.5 * (r0 + r1)
            for c in range(SIDES):
                a = int(aligned[k, c])
                b = int(aligned[k + 1, c])
                lb = float(np.linalg.norm(bind[b, :2] - bind[a, :2]))
                mid = 0.5 * (bind[a, :2] + bind[b, :2])
                depth = float((mid - ctr) @ nrm) / max(rad, 1e-9)
                pre[(k, c)] = (lb, depth)

        def solve(ang, use_law):
            mc.setAttr(CHILD + ".rotateZ", ang)
            mc.refresh(force=True)
            mc.setAttr(SKIN + ".algorithmType", 0)
            mc.refresh(force=True)
            p0 = read(src)
            mc.setAttr(SKIN + ".algorithmType", 5)
            mc.refresh(force=True)
            p5 = read(src)
            star = shape(p5, p0, ang)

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

            # build targets
            tgt = {}
            for k in range(LO_RING, HI_RING):
                for c in range(SIDES):
                    a = int(aligned[k, c])
                    b = int(aligned[k + 1, c])
                    want = star[b, :2] - star[a, :2]
                    lw = np.linalg.norm(want)
                    if lw < 1e-12:
                        tgt[(k, c)] = np.zeros(2)
                        continue
                    u = want / lw
                    if use_law:
                        lb, depth = pre[(k, c)]
                        lw = lb * ratio_law(ang, depth)
                    tgt[(k, c)] = u * lw

            free_ids = aligned[FREE].ravel()
            nf = len(free_ids)
            idx_of = {int(v): i for i, v in enumerate(free_ids)}
            rows, rhs = [], []
            for k in range(LO_RING, HI_RING):
                for c in range(SIDES):
                    vi = int(aligned[k, c])
                    vj = int(aligned[k + 1, c])
                    t = tgt[(k, c)]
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
                        rhs.append(t[dim] - base[dim])
            M = np.array(rows)
            bv = np.array(rhs)
            sol = np.linalg.solve(M.T @ M + 1e-3 * np.eye(3 * nf), M.T @ bv)
            dc = dc_alg5.copy()
            for vid, i in idx_of.items():
                dc[vid] = sol[3 * i:3 * i + 3]
            mag = np.linalg.norm(dc, axis=1)
            over = mag > BUDGET
            if over.any():
                dc[over] *= (BUDGET / mag[over])[:, None]
                mag = np.linalg.norm(dc, axis=1)
            p_out = inject(dc)
            return dict(p0=p0, p5=p5, star=star, p_out=p_out, dc=dc,
                        mag=mag, tgt=tgt, over=int(over.sum()))

        print("single-variable control: lengths from the law, directions from "
              "the shape target\n")
        for ang in ANGLES:
            a_law = solve(ang, True)
            b_full = solve(ang, False)

            def metrics(r):
                pout, star, p5 = r["p_out"], r["star"], r["p5"]
                err_len = []
                err_dir = []
                for k in range(LO_RING, HI_RING):
                    for c in range(SIDES):
                        a = int(aligned[k, c])
                        b = int(aligned[k + 1, c])
                        got = pout[b, :2] - pout[a, :2]
                        want = star[b, :2] - star[a, :2]
                        err_len.append(abs(np.linalg.norm(got)
                                           - np.linalg.norm(want)))
                        if np.linalg.norm(got) > 1e-9 and np.linalg.norm(want) > 1e-9:
                            cs = (got @ want) / (np.linalg.norm(got)
                                                 * np.linalg.norm(want))
                            err_dir.append(np.degrees(np.arccos(
                                np.clip(cs, -1.0, 1.0))))
                t5 = np.array([signed_turn(p5[aligned[99, c], :2],
                                           p5[aligned[100, c], :2],
                                           p5[aligned[101, c], :2])
                               for c in range(SIDES)])
                to = np.array([signed_turn(pout[aligned[99, c], :2],
                                           pout[aligned[100, c], :2],
                                           pout[aligned[101, c], :2])
                               for c in range(SIDES)])
                lens = [np.linalg.norm(pout[aligned[k + 1, c], :2]
                                       - pout[aligned[k, c], :2])
                        for k in range(LO_RING, HI_RING)
                        for c in range(SIDES)]
                return (float(np.mean(err_len)), float(np.max(err_len)),
                        float(np.mean(err_dir)),
                        float(np.median(t5)), float(np.median(to)),
                        float(min(lens)))

            for tag, r in (("law", a_law), ("full", b_full)):
                el_m, el_x, ed_m, t5m, tom, lmin = metrics(r)
                mag = r["mag"]
                in_win = mag[aligned[FREE].ravel()].max()
                print("angle %5.0f  %-4s  len_err mean %.5f max %.5f  "
                      "dir_err mean %.2f deg  turn med %6.2f -> %6.2f  "
                      "min_len %.5f  |dc|win %.4f |dc|all %.4f"
                      % (ang, tag, el_m, el_x, ed_m, t5m, tom, lmin,
                         in_win, mag.max()))
            print()
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
r"""Local solve: core solved from p0, joint blended, rest keeps algorithm 5.

Regions (all by fixed vertex id, window shared with RedlineShape):
  core   station in [-1.92, -0.36]   direct dc_star = A^+ (p* - p0)
  joint  two rings either side       dc = (1-alpha) dc_alg5 + alpha dc_star
                                     alpha runs 1 at the core edge, 0 outside
  rest   everything else             dc = dc_alg5

The equivalent algorithm 5 offset is recovered as A^+ (p_alg5 - p0). That is
validated by reconstructing p_alg5 from it before it is used as the baseline.

    mayapy tests/local_solve.py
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
CORE_LO, CORE_HI = -1.92, -0.36
JOINT_RINGS = 2
TOL = 1e-6
ANGLES = (118.0, 120.0, 125.0, 130.0, 135.0, 140.0, 147.0)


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


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_regions(shape):
    """Return core/joint/rest vertex ids plus per-joint-ring alpha weights."""
    aligned = shape.aligned
    ring_st = shape.bind[aligned, 0].mean(axis=1)

    core_rings = np.nonzero((ring_st >= CORE_LO - TOL) &
                            (ring_st <= CORE_HI + TOL))[0]
    lo, hi = int(core_rings.min()), int(core_rings.max())
    core = aligned[core_rings].ravel()

    # joint rings: the two rings outside each end of the core
    head = np.arange(max(0, lo - JOINT_RINGS), lo)
    tail = np.arange(hi + 1, min(RINGS, hi + 1 + JOINT_RINGS))
    # alpha per joint ring: 1 at the ring touching the core, 0 at the far edge
    alpha_ring = {}
    for d, r in enumerate(reversed(head), start=1):      # nearest last
        alpha_ring[int(r)] = smoothstep(1.0 - d / (JOINT_RINGS + 1.0))
    for d, r in enumerate(tail, start=1):
        alpha_ring[int(r)] = smoothstep(1.0 - d / (JOINT_RINGS + 1.0))

    joint = np.r_[aligned[head].ravel(), aligned[tail].ravel()]
    inside = np.unique(np.r_[core, joint])
    rest = np.setdiff1d(np.arange(len(ring_st) * 0 + shape.bind.shape[0]),
                        inside)

    # per-vertex alpha: 1 inside the core (use the direct solve),
    # smoothstep down to 0 across the joint rings (fall back to alg5)
    alpha = np.zeros(shape.bind.shape[0])
    alpha[core] = 1.0
    for r, a in alpha_ring.items():
        alpha[aligned[r]] = a
    return dict(core=core, joint=joint, rest=rest, inside=inside,
                alpha=alpha, core_rings=core_rings, head=head, tail=tail,
                ring_st=ring_st)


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
        reg = build_regions(shape)
        core, joint, rest = reg["core"], reg["joint"], reg["rest"]
        alpha, ring_st = reg["alpha"], reg["ring_st"]
        print("core  %5d verts  rings %d..%d  station %+.2f..%+.2f"
              % (len(core), reg["core_rings"].min(), reg["core_rings"].max(),
                 ring_st[reg["core_rings"]].min(),
                 ring_st[reg["core_rings"]].max()))
        print("joint %5d verts  rings %s  station %s"
              % (len(joint), np.r_[reg["head"], reg["tail"]].tolist(),
                 np.array2string(ring_st[np.r_[reg["head"], reg["tail"]]],
                                 precision=2)))
        print("rest  %5d verts" % len(rest))

        print("\n%7s %10s %10s %10s %10s %10s %9s %6s %10s"
              % ("angle", "core_err", "joint_err", "rest_err",
                 "core_dc", "joint_dc", "all_dc", "capped", "mix_err"))
        rows = []
        band_rings = np.arange(max(0, reg["head"].min() - 2),
                               min(RINGS, reg["tail"].max() + 3))

        for ang in ANGLES:
            mc.setAttr(CHILD + ".rotateZ", ang)
            mc.refresh(force=True)

            mc.setAttr(SKIN + ".algorithmType", 0)
            mc.refresh(force=True)
            p0 = read(src)
            mc.setAttr(SKIN + ".algorithmType", 5)
            mc.refresh(force=True)
            p_alg5 = read(src)
            star = shape(p_alg5, p0, ang)

            cols = []
            for a in range(3):
                off = np.zeros((n, 3))
                off[:, a] = 1.0
                cols.append(inject(off) - p0)
            A = np.stack(cols, axis=2)

            # baseline: equivalent algorithm 5 offset, validated by reconstruction
            dc_alg5 = pinv_apply(A, p_alg5 - p0)
            recon = p0 + np.einsum("nij,nj->ni", A, dc_alg5)
            base_err = np.linalg.norm(recon - p_alg5, axis=1).max()

            # direct solve for the shape, only where we will use it
            src_idx = reg["inside"]
            dc_star = pinv_apply(A, star - p0, idx=src_idx)

            # blend: core keeps dc_star, joint mixes, rest keeps dc_alg5
            dc = dc_alg5.copy()
            a_ = alpha[:, None]
            dc[src_idx] = (1.0 - a_[src_idx]) * dc_alg5[src_idx] \
                + a_[src_idx] * dc_star[src_idx]

            mag = np.linalg.norm(dc, axis=1)
            over = mag > BUDGET
            if over.any():
                dc[over] *= (BUDGET / mag[over])[:, None]
            mag = np.linalg.norm(dc, axis=1)

            p_out = inject(dc)

            e_core = np.linalg.norm(p_out[core] - star[core], axis=1).max()
            e_joint = np.linalg.norm(p_out[joint] - star[joint], axis=1).max()
            e_rest = np.linalg.norm(p_out[rest] - p_alg5[rest], axis=1).max()

            # expected mixed target: CoR is affine in the centre offset, so
            #   p_mix = (1-a) p_alg5 + a (p0 + A dc_star)
            # This says whether the injection applied exactly what we asked.
            p_star_abs = p0 + np.einsum("nij,nj->ni", A, dc_star)
            a_ = alpha[:, None]
            p_mix = (1.0 - a_) * p_alg5 + a_ * p_star_abs
            e_mix = np.linalg.norm(p_out - p_mix, axis=1).max()
            n_cap_inside = int(over[reg["inside"]].sum())

            print("%7.1f %10.2e %10.2e %10.2e %10.4f %10.4f %9.4f %6d %10.2e"
                  % (ang, e_core, e_joint, e_rest, mag[core].max(),
                     mag[joint].max(), mag.max(), int(over.sum()), e_mix))
            rows.append(dict(ang=ang, e_core=e_core, e_joint=e_joint,
                             e_rest=e_rest, dc_core=float(mag[core].max()),
                             dc_joint=float(mag[joint].max()),
                             capped=int(over.sum()), cap_inside=n_cap_inside,
                             base=float(base_err), e_mix=float(e_mix)))

        # ---- boundary geometry at 140 ----
        mc.setAttr(CHILD + ".rotateZ", 140.0)
        mc.refresh(force=True)
        mc.setAttr(SKIN + ".algorithmType", 0)
        mc.refresh(force=True)
        p0 = read(src)
        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)
        p_a5 = read(src)
        star = shape(p_a5, p0, 140.0)
        cols = []
        for a in range(3):
            off = np.zeros((n, 3))
            off[:, a] = 1.0
            cols.append(inject(off) - p0)
        A = np.stack(cols, axis=2)
        dc_alg5 = pinv_apply(A, p_a5 - p0)
        dc_star = pinv_apply(A, star - p0, idx=reg["inside"])
        dc = dc_alg5.copy()
        a_ = alpha[:, None]
        dc[reg["inside"]] = (1.0 - a_[reg["inside"]]) * dc_alg5[reg["inside"]] \
            + a_[reg["inside"]] * dc_star[reg["inside"]]
        p_b = inject(dc)

        aligned = shape.aligned
        print("\nboundary band: per-ring turn / edge over one meridian column,"
              " injected vs alg5")
        print("%6s %9s %10s %10s %10s %10s"
              % ("ring", "station", "turn_inj", "turn_a5", "edge_inj", "edge_a5"))

        def tile(P, rings, col=0):
            Q3 = P[aligned[rings]]                    # (k, 80, 3)
            Q = Q3[:, col, :2]                        # (k, 2) one meridian
            u = Q[1:-1] - Q[:-2]
            v = Q[2:] - Q[1:-1]
            cr = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            dt = u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1]
            turn = np.degrees(np.arctan2(cr, dt))
            el = np.linalg.norm(np.diff(Q3, axis=0), axis=2)[:, col]
            return turn, el

        # report both ends separately: head (station < core) and tail (station > core)
        ends = (("head", np.arange(max(0, reg["head"].min() - 2),
                                   min(RINGS, reg["head"].max() + 3))),
                ("tail", np.arange(max(0, reg["tail"].min() - 2),
                                   min(RINGS, reg["tail"].max() + 3))))
        for tag, rings in ends:
            t_i, e_i = tile(p_b, rings)
            t_a, e_a = tile(p_a5, rings)
            print("  --- %s end (rings %d..%d) ---"
                  % (tag, rings.min(), rings.max()))
            for k in range(len(rings) - 2):
                mark = "  << boundary" if abs(
                    ring_st[rings[k + 1]] - CORE_LO) < 1e-6 or abs(
                    ring_st[rings[k + 1]] - CORE_HI) < 1e-6 else ""
                print("%6d %9.3f %10.2f %10.2f %10.5f %10.5f%s"
                      % (rings[k + 1], ring_st[rings[k + 1]],
                         np.abs(t_i[k]).max(), np.abs(t_a[k]).max(),
                         e_i[k].min(), e_a[k].min(), mark))

        print("\nSUMMARY")
        print("  core err max   %.2e" % max(r["e_core"] for r in rows))
        print("  joint err max  %.2e  (relative to star: how far the joint"
              " is from the full reshape)" % max(r["e_joint"] for r in rows))
        print("  rest err max   %.2e  (should track alg5)"
              % max(r["e_rest"] for r in rows))
        print("  mix err max    %.2e  (injected vs expected mixed target)"
              % max(r["e_mix"] for r in rows))
        print("  core dc max    %.4f" % max(r["dc_core"] for r in rows))
        print("  joint dc max   %.4f" % max(r["dc_joint"] for r in rows))
        print("  baseline recon max %.2e" % max(r["base"] for r in rows))
        print("  capped verts   %d..%d  (inside core+joint: %d)"
              % (min(r["capped"] for r in rows),
                 max(r["capped"] for r in rows),
                 max(r["cap_inside"] for r in rows)))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

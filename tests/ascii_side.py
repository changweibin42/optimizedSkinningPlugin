# -*- coding: utf-8 -*-
r"""Compare the solved mesh against the saved preview in the bend plane.

The redline fix lives in the XY plane, so an ASCII side view of the inner rail
per station tells us whether the silhouette matches, without a GUI.

    mayapy tests/ascii_side.py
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
PREVIEW = "case3LiveOutlinePreview1"
SIDES, RINGS = 80, 201
BUDGET = 16.0
CORE_LO, CORE_HI = -1.92, -0.36
JOINT_RINGS = 2
TOL = 1e-6
W, H = 78, 30


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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


def build_regions(shape):
    aligned = shape.aligned
    ring_st = shape.bind[aligned, 0].mean(axis=1)
    core_rings = np.nonzero((ring_st >= CORE_LO - TOL) &
                            (ring_st <= CORE_HI + TOL))[0]
    lo, hi = int(core_rings.min()), int(core_rings.max())
    core = aligned[core_rings].ravel()
    head = np.arange(max(0, lo - JOINT_RINGS), lo)
    tail = np.arange(hi + 1, min(RINGS, hi + 1 + JOINT_RINGS))
    alpha = np.zeros(shape.bind.shape[0])
    alpha[core] = 1.0
    for d, r in enumerate(reversed(head), start=1):
        alpha[aligned[r]] = smoothstep(1.0 - d / (JOINT_RINGS + 1.0))
    for d, r in enumerate(tail, start=1):
        alpha[aligned[r]] = smoothstep(1.0 - d / (JOINT_RINGS + 1.0))
    joint = np.r_[aligned[head].ravel(), aligned[tail].ravel()]
    inside = np.unique(np.r_[core, joint])
    rest = np.setdiff1d(np.arange(shape.bind.shape[0]), inside)
    return dict(core=core, joint=joint, rest=rest, inside=inside, alpha=alpha,
                core_rings=core_rings, ring_st=ring_st,
                aligned=aligned)


def ascii_view(P, aligned, ring_st, title):
    """Inner rail (max y per ring) in the XY plane as ASCII."""
    rail = P[aligned[np.arange(RINGS)], :2]
    # one representative per ring: the vertex with max bind y
    bind = None
    return rail


def draw(panels, labels, xs, ys):
    """Overlay panels sharing the same scale."""
    rows = []
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    pad = 0.4
    dx, dy = (x1 - x0) + pad, (y1 - y0) + pad
    for pi, (pts, lab) in enumerate(zip(panels, labels)):
        grid = [[" "] * W for _ in range(H)]
        for (px, py) in pts:
            cx = int((px - x0 + pad * 0.5) / dx * (W - 1))
            cy = int((y1 - py + pad * 0.5) / dy * (H - 1))
            if 0 <= cx < W and 0 <= cy < H:
                grid[cy][cx] = lab
        rows.append(["".join(r) for r in grid])
    out = []
    for r in range(H):
        out.append("  ".join(rows[p][r] for p in range(len(rows))))
    return out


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
        prev = mc.listRelatives(PREVIEW, shapes=True,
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

        preview = read(prev)
        mc.setAttr(SKIN + ".algorithmType", 0)
        mc.refresh(force=True)
        p0 = read(src)
        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)
        p_alg5 = read(src)

        shape = rs.RedlineShape(bind)
        star = shape(p_alg5, p0, 140.0)
        reg = build_regions(shape)
        aligned = reg["aligned"]
        ring_st = reg["ring_st"]

        cols = []
        for a in range(3):
            off = np.zeros((n, 3))
            off[:, a] = 1.0
            cols.append(inject(off) - p0)
        A = np.stack(cols, axis=2)

        dc_alg5 = pinv_apply(A, p_alg5 - p0)
        dc_star = pinv_apply(A, star - p0, idx=reg["inside"])
        dc = dc_alg5.copy()
        a_ = reg["alpha"][:, None]
        dc[reg["inside"]] = (1.0 - a_[reg["inside"]]) * dc_alg5[reg["inside"]] \
            + a_[reg["inside"]] * dc_star[reg["inside"]]
        mag = np.linalg.norm(dc, axis=1)
        over = mag > BUDGET
        if over.any():
            dc[over] *= (BUDGET / mag[over])[:, None]
        p_out = inject(dc)

        # inner rail: vertex with max y in each ring, in bind space
        idx = aligned[np.arange(RINGS), np.argmax(bind[aligned], axis=2)[:, 1]]
        rails = {
            "=-": preview[idx][:, :2],
            "o": p_alg5[idx][:, :2],
            "+": p_out[idx][:, :2],
            "*": star[idx][:, :2],
        }
        allxy = np.vstack([v for v in rails.values()])
        img = draw(list(rails.values()), list(rails.keys()),
                   allxy[:, 0], allxy[:, 1])
        print("inner rail in XY   ( * star   + local solve   o alg5   = preview )")
        for line in img:
            print(line)

        d_sol = np.linalg.norm(p_out - preview, axis=1)
        d_sta = np.linalg.norm(star - preview, axis=1)
        print("\n|p_out - preview| max %.4f  mean %.4f"
              % (d_sol.max(), d_sol.mean()))
        print("|star  - preview| max %.4f  mean %.4f"
              % (d_sta.max(), d_sta.mean()))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

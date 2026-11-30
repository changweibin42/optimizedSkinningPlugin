# -*- coding: utf-8 -*-
r"""诊断：局部求解结果 vs 场景里的 case3LiveOutlinePreview1。

在 140 度，比较：
  star     = RedlineShape(p_alg5, p0, bend)      造型目标
  p_out    = alg8 注入 dc_total 的结果            局部求解
  preview  = 场景里的 case3LiveOutlinePreview1

找出到底哪一步不一致。

    mayapy tests/diff_preview.py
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
PREVIEW = "case3LiveOutlinePreview1"
SIDES, RINGS = 80, 201
BUDGET = 16.0


def pinv_apply(A, vec, idx=None):
    n = len(vec)
    dc = np.zeros((n, 3))
    sel = np.arange(n) if idx is None else idx
    for i in sel:
        Ai = np.asarray(A[i], float)
        U, S, Vt = np.linalg.svd(Ai)
        Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
        dc[i] = (Vt.T @ np.diag(Sinv) @ U.T) @ vec[i]
    return dc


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

        print("scene rotateZ = %.4f" % mc.getAttr(CHILD + ".rotateZ"))
        preview = read(prev)

        # 场景当前预览 vs 我们的造型目标
        mc.setAttr(SKIN + ".algorithmType", 0)
        mc.refresh(force=True)
        p0 = read(src)
        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)
        p_alg5 = read(src)

        sh = rs.RedlineShape(bind)
        star = sh(p_alg5, p0, abs(mc.getAttr(CHILD + ".rotateZ")))

        d_star_prev = np.linalg.norm(star - preview, axis=1)
        print("\n[1] star vs preview : max %.4e  mean %.4e"
              % (d_star_prev.max(), d_star_prev.mean()))

        # 局部求解
        aligned = sh.aligned
        ring_st = bind[aligned, 0].mean(axis=1)
        core_rings = np.nonzero((ring_st >= -1.92) & (ring_st <= -0.24))[0]
        core = aligned[core_rings].ravel()
        lo, hi = int(core_rings.min()), int(core_rings.max())
        joint = aligned[np.r_[np.arange(max(0, lo - 2), lo),
                              np.arange(hi + 1, min(RINGS, hi + 3))]].ravel()
        inside = np.unique(np.r_[core, joint])
        outside = np.setdiff1d(np.arange(n), inside)

        cols = []
        for a in range(3):
            off = np.zeros((n, 3))
            off[:, a] = 1.0
            cols.append(inject(off) - p0)
        A = np.stack(cols, axis=2)

        dc_alg5 = pinv_apply(A, p_alg5 - p0)
        delta = np.zeros((n, 3))
        delta[inside] = (star - p_alg5)[inside]
        dc_local = pinv_apply(A, delta, idx=inside)
        dc = dc_alg5 + dc_local
        mag = np.linalg.norm(dc, axis=1)
        over = mag > BUDGET
        if over.any():
            dc[over] *= (BUDGET / mag[over])[:, None]
        p_out = inject(dc)

        d_out_prev = np.linalg.norm(p_out - preview, axis=1)
        d_out_star = np.linalg.norm(p_out - star, axis=1)
        print("[2] p_out vs preview: max %.4e  mean %.4e"
              % (d_out_prev.max(), d_out_prev.mean()))
        print("[3] p_out vs star   : max %.4e  mean %.4e"
              % (d_out_star.max(), d_out_star.mean()))
        print("[4] p_alg5 vs preview: max %.4e" %
              np.linalg.norm(p_alg5 - preview, axis=1).max())

        # 差异落在哪些环
        for tag, d in (("star-prev", d_star_prev), ("out-prev", d_out_prev)):
            bad = np.nonzero(d > 1e-3)[0]
            if len(bad) == 0:
                print("\n%s: 无 >1e-3 的顶点" % tag)
                continue
            rings_bad = np.unique(bad // SIDES)
            print("\n%s: %d 顶点 >1e-3，涉及 %d 个 80 点块（id//80 = %s）"
                  % (tag, len(bad), len(rings_bad), rings_bad[:12].tolist()))
            print("    最大差顶点 %d  station %+.3f  d=%.5f"
                  % (int(bad[np.argmax(d[bad])]), bind[bad[np.argmax(d[bad])], 0],
                     d[bad].max()))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

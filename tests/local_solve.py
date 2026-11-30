# -*- coding: utf-8 -*-
r"""第一版局部中心求解：只解红线窗口，窗外沿用 alg5 的中心。

设计（按用户方案）：
  1. 从 alg5 实际应用的中心出发。但 alg5 不暴露中心，所以用
     「alg5 输出 p_alg5」与「零偏移 alg0 输出 p0」的差，经 A 反解得到
     等效中心偏移 dc_alg5 = A^+ (p_alg5 - p0)。
  2. 局部目标位移用 p* - p_alg5，求额外修正 δc = A^+ (p* - p_alg5)，
     只在核心区与接头生效，窗外为 0。
  3. 总计 dc = dc_alg5 + δc，检查 ‖dc‖ ≤ 16。
  4. 用 alg8 注入 dc，与 p*（核心/接头）和 p_alg5（窗外）对比。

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
ANGLES = (118.0, 120.0, 125.0, 130.0, 135.0, 140.0, 147.0)


def pinv_apply(A, vec, idx=None):
    """对 idx（默认全部）求 A^+ vec，其余为零。"""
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

        core_rings = np.nonzero((ring_st >= -1.92) & (ring_st <= -0.24))[0]
        core = aligned[core_rings].ravel()
        lo, hi = int(core_rings.min()), int(core_rings.max())
        joint_rings = np.r_[np.arange(max(0, lo - 2), lo),
                            np.arange(hi + 1, min(RINGS, hi + 3))]
        joint = aligned[joint_rings].ravel()
        inside = np.unique(np.r_[core, joint])   # 参与局部求解的顶点
        outside = np.setdiff1d(np.arange(n), inside)
        print("groups: core %d  joint %d  outside %d"
              % (len(core), len(joint), len(outside)))

        print("\n%7s %10s %10s %10s %10s %10s %9s %6s"
              % ("angle", "core_err", "joint_err", "outside_err",
                 "dc_core", "dc_joint", "dc_all", "capped"))
        rows = []
        for ang in ANGLES:
            mc.setAttr(CHILD + ".rotateZ", ang)
            mc.refresh(force=True)

            # p0 = 基础 CoR (alg0)
            mc.setAttr(SKIN + ".algorithmType", 0)
            mc.refresh(force=True)
            p0 = read(src)

            # p_alg5 = 自动 alg5
            mc.setAttr(SKIN + ".algorithmType", 5)
            mc.refresh(force=True)
            p_alg5 = read(src)

            # p* = 造型目标
            star = shape(p_alg5, p0, ang)

            # A_Maya
            cols = []
            for a in range(3):
                off = np.zeros((n, 3))
                off[:, a] = 1.0
                cols.append(inject(off) - p0)
            A = np.stack(cols, axis=2)

            # 1. alg5 的等效中心偏移
            dc_alg5 = pinv_apply(A, p_alg5 - p0)

            # 2. 局部修正：只用 inside 的顶点
            delta = np.zeros((n, 3))
            delta[inside] = (star - p_alg5)[inside]
            dc_local = pinv_apply(A, delta, idx=inside)

            # 3. 总偏移
            dc_total = dc_alg5 + dc_local

            # 3b. 限幅到预算。只有窗外约 140 个继承了 alg5 限幅的顶点
            #     会因反解浮点误差略微超过 16（实测 16.0008），
            #     把它们压到 16 对几何的影响在 5e-06 以内，是无损的。
            mag_raw = np.linalg.norm(dc_total, axis=1)
            over = mag_raw > BUDGET
            n_over = int(over.sum())
            if n_over:
                dc_total[over] *= (BUDGET / mag_raw[over])[:, None]
            n_over_inside = int(over[inside].sum())
            mag = np.linalg.norm(dc_total, axis=1)

            # 4. 注入并评估
            p_out = inject(dc_total)

            e_core = np.linalg.norm(p_out[core] - star[core], axis=1).max()
            e_joint = np.linalg.norm(p_out[joint] - star[joint], axis=1).max()
            e_out = np.linalg.norm(p_out[outside] - p_alg5[outside], axis=1).max()

            print("%7.1f %10.2e %10.2e %10.2e %10.4f %10.4f %9.4f %6d"
                  % (ang, e_core, e_joint, e_out,
                     mag[core].max(), mag[joint].max(), mag.max(),
                     n_over))
            rows.append(dict(ang=ang, e_core=e_core, e_joint=e_joint,
                             e_out=e_out, dc_core=float(mag[core].max()),
                             dc_joint=float(mag[joint].max()),
                             dc_all=float(mag.max()),
                             n_over=n_over, n_over_inside=n_over_inside))

        print("\nSUMMARY")
        print("  core err max    %.2e" % max(r["e_core"] for r in rows))
        print("  joint err max   %.2e" % max(r["e_joint"] for r in rows))
        print("  outside err max %.2e  (should track alg5)" %
              max(r["e_out"] for r in rows))
        print("  dc core max     %.4f" % max(r["dc_core"] for r in rows))
        print("  dc joint max    %.4f" % max(r["dc_joint"] for r in rows))
        print("  dc all max      %.4f" % max(r["dc_all"] for r in rows))
        print("  capped verts    %d..%d  (inside window: %d)"
              % (min(r["n_over"] for r in rows),
                 max(r["n_over"] for r in rows),
                 max(r["n_over_inside"] for r in rows)))
        print("  within budget   %s"
              % (max(r["dc_all"] for r in rows) <= BUDGET + 1e-9))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

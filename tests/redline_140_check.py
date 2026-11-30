# -*- coding: utf-8 -*-
r"""140 度单帧确认：正确的窗口分组 + 三项检查。

1. 目标对拍是否仍约 1.5e-6（重分组不应改变 nogap 目标）
2. Maya 注入误差：核心区 / 两端接头 / 窗外，含跨窗口边界的转角与最短环距
3. 总中心行程：核心 / 接头 / 窗外，同一单位

窗口与造型共用同一份顶点 ID 掩码（RedlineShape.aligned）。

    mayapy tests/redline_140_check.py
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
ANG = 140.0


def pinv_apply(A, vec):
    dc = np.zeros((len(vec), 3))
    for i in range(len(vec)):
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

        # ---- 唯一的窗口定义，与造型共用 ----
        shape = rs.RedlineShape(bind)
        aligned = shape.aligned
        ring_st = bind[aligned, 0].mean(axis=1)

        core_rings = np.nonzero((ring_st >= -1.92) & (ring_st <= -0.24))[0]
        core = aligned[core_rings].ravel()
        lo, hi = int(core_rings.min()), int(core_rings.max())
        head_rings = np.arange(max(0, lo - 2), lo)
        tail_rings = np.arange(hi + 1, min(RINGS, hi + 3))
        joint = aligned[np.r_[head_rings, tail_rings]].ravel()
        rest = np.setdiff1d(np.arange(n), np.r_[core, joint])

        print("=" * 72)
        print("窗口分组（按 bind 的 station 建环，与造型共用 aligned）")
        print("=" * 72)
        print("  core  %4d 点  rings %d..%d  station %.2f .. %.2f"
              % (len(core), lo, hi, ring_st[lo], ring_st[hi]))
        print("  joint %4d 点  rings %s  station %s"
              % (len(joint), np.r_[head_rings, tail_rings].tolist(),
                 np.array2string(ring_st[np.r_[head_rings, tail_rings]],
                                 precision=2)))
        print("  rest  %5d 点" % len(rest))
        print("  三组互不重叠：%s"
              % (len(np.intersect1d(core, joint)) == 0
                 and len(np.intersect1d(core, rest)) == 0
                 and len(np.intersect1d(joint, rest)) == 0))
        print("  合计 %d == %d" % (len(core) + len(joint) + len(rest), n))

        # ---- 1. 目标对拍 ----
        mc.setAttr(CHILD + ".rotateZ", ANG)
        mc.refresh(force=True)
        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)
        alg5 = read(src)
        p0 = inject(np.zeros((n, 3)))
        star = shape(alg5, p0, ANG)
        ui = read(prev)
        d_ui = np.linalg.norm(star - ui, axis=1)
        print("\n1) 目标对拍 vs 保存预览：max %.6e  顶点 %d"
              % (d_ui.max(), int(np.argmax(d_ui))))

        # ---- 2. 注入误差 ----
        cols = []
        for a in range(3):
            off = np.zeros((n, 3))
            off[:, a] = 1.0
            cols.append(inject(off) - p0)
        A = np.stack(cols, axis=2)

        dc = pinv_apply(A, star - p0)
        p_inj = inject(dc)
        err = np.linalg.norm(p_inj - star, axis=1)
        mag = np.linalg.norm(dc, axis=1)

        print("\n2) Maya 注入误差")
        for tag, ids in (("core", core), ("joint", joint), ("rest", rest)):
            print("   %-6s mean %.6e  max %.6e  顶点 %d"
                  % (tag, err[ids].mean(), err[ids].max(),
                     int(ids[np.argmax(err[ids])])))

        # 跨窗口边界的转角与最短环距（沿经线，窗口两侧各三环）
        print("\n   跨窗口边界的经线几何（head 侧 rings %d..%d，tail 侧 %d..%d）"
              % (max(0, lo - 3), lo, hi, min(RINGS - 1, hi + 3)))
        def meridian(rings):
            Q = p_inj[aligned[rings]]
            u = Q[1:-1] - Q[:-2]
            v = Q[2:] - Q[1:-1]
            cr = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            dt = u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1]
            turn = np.degrees(np.arctan2(cr, dt))
            el = np.linalg.norm(np.diff(Q, axis=0), axis=2)
            return turn, el

        for tag, rr in (("head", np.arange(max(0, lo - 4), lo + 4)),
                        ("tail", np.arange(hi - 3, min(RINGS, hi + 5)))):
            turn, el = meridian(rr)
            print("   %-5s rings %d..%d  最大|转角| %7.2f   最短环距 %.5f"
                  % (tag, rr.min(), rr.max(),
                     np.abs(turn).max(),
                     el[el > 1e-9].min() if (el > 1e-9).any() else 0.0))

        # 对照：不做修正（纯 alg5）在同一区间的几何
        print("\n   对照：纯算法 5 输出在相同区间")
        p_alg5_ref = p_inj  # placeholder
        save = p_inj
        p_inj = alg5
        for tag, rr in (("head", np.arange(max(0, lo - 4), lo + 4)),
                        ("tail", np.arange(hi - 3, min(RINGS, hi + 5)))):
            turn, el = meridian(rr)
            print("   %-5s rings %d..%d  最大|转角| %7.2f   最短环距 %.5f"
                  % (tag, rr.min(), rr.max(), np.abs(turn).max(),
                     el[el > 1e-9].min() if (el > 1e-9).any() else 0.0))
        p_inj = save

        # ---- 3. 行程 ----
        print("\n3) 总中心行程（与注入同一单位）")
        for tag, ids in (("core", core), ("joint", joint), ("rest", rest)):
            print("   %-6s max %.4f  p95 %.4f  >%.0f 的顶点 %d"
                  % (tag, mag[ids].max(), np.percentile(mag[ids], 95),
                     BUDGET, int((mag[ids] > BUDGET + 1e-9).sum())))
        print("   全部   max %.4f   >%.0f 的顶点 %d"
              % (mag.max(), BUDGET, int((mag > BUDGET + 1e-9).sum())))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

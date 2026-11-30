# -*- coding: utf-8 -*-
r"""按固定 1040 个红线窗口顶点 ID，重算各角度的总中心行程。

分三组报告：核心区 / 接头（窗口外各两圈）/ 窗口外其余。
目标用 p*（含 alg5 继承），行程用 A_Maya 反解的总量。

    mayapy tests/redline_travel.py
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

        rid = np.array([
            (lambda s: s[int(np.argmax(bind[s, 1]))])(
                np.arange(r * SIDES, (r + 1) * SIDES)) for r in range(RINGS)])
        rst = bind[rid, 0]

        # 正确的环定义必须按 x 精确筛选（与 RedlineShape 一致），
        # 不能用「每 80 点取一个」——那是错的，实测每 80 点跨 4 个 station。
        shape = rs.RedlineShape(bind)
        aligned = shape.aligned                  # (201, 80)
        ring_st = bind[aligned, 0].mean(axis=1)  # 每环的 station

        core_rings = np.nonzero((ring_st >= -1.92) & (ring_st <= -0.24))[0]
        core = aligned[core_rings].ravel()
        lo, hi = int(core_rings.min()), int(core_rings.max())
        joint_rings = np.r_[max(0, lo - 2):lo, hi + 1:min(RINGS, hi + 3)]
        joint = aligned[joint_rings].ravel()
        rest = np.setdiff1d(np.arange(n), np.r_[core, joint])
        print("core %d  joint %d  rest %d" % (len(core), len(joint), len(rest)))
        print("core rings %d..%d  (station %.2f..%.2f) 共 %d 环"
              % (lo, hi, ring_st[lo], ring_st[hi], len(core_rings)))
        print("joint rings %s  station %s"
              % (joint_rings.tolist(),
                 np.array2string(ring_st[joint_rings], precision=2)))
        print()

        print("%7s %11s %11s %11s %11s %11s %11s"
              % ("angle", "core_max", "core_p95", "joint_max",
                 "rest_max", "all_max", ">16 count"))
        for ang in ANGLES:
            mc.setAttr(CHILD + ".rotateZ", ang)
            mc.refresh(force=True)
            mc.setAttr(SKIN + ".algorithmType", 5)
            mc.refresh(force=True)
            alg5 = read(src)
            p0 = inject(np.zeros((n, 3)))
            star = shape(alg5, p0, ang)

            cols = []
            for a in range(3):
                off = np.zeros((n, 3))
                off[:, a] = 1.0
                cols.append(inject(off) - p0)
            A = np.stack(cols, axis=2)

            dc = pinv_apply(A, star - p0)
            mag = np.linalg.norm(dc, axis=1)
            print("%7.1f %11.4f %11.4f %11.4f %11.4f %11.4f %11d"
                  % (ang, mag[core].max(), np.percentile(mag[core], 95),
                     mag[joint].max(), mag[rest].max(), mag.max(),
                     int((mag > BUDGET + 1e-9).sum())))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

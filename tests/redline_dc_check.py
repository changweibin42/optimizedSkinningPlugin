# -*- coding: utf-8 -*-
r"""核对顶点 629 的原始 dc，区分「真实反解值」与「继承上游限幅」。

140 与 147 两帧，在顶点 629 上打印：
  1. pinv 刚返回的 ||dc_raw|| 与实际写入数组的 ||dc_sent||
  2. ||p* - p_alg5||：目标是否继承了自动算法 5 的位置
  3. ||p_injected - (p0 + A_Maya @ dc_sent)||：Maya 输出与写入量是否一致

另把同一份解显式压到 16.0 再注入，测 629 与整个窗口的差异。

    mayapy tests/redline_dc_check.py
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
TARGET_ID = 629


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

        def shape_of(name):
            if mc.nodeType(name) == "mesh":
                return name
            sh = mc.listRelatives(name, shapes=True, noIntermediate=True,
                                  fullPath=True, type="mesh") or []
            return sh[0] if sh else None

        src = shape_of("pCylinderTarget")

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
            sent = np.asarray(mc.getAttr(SKIN + ".corFitOffsets"),
                              float).reshape(-1, 3)
            return read(src), sent

        ring_ids = np.array([
            (lambda seg: seg[int(np.argmax(bind[seg, 1]))])(
                np.arange(r * SIDES, (r + 1) * SIDES))
            for r in range(RINGS)])
        ring_st = bind[ring_ids, 0]
        win = (ring_st >= -1.92) & (ring_st <= -0.24)
        ks = np.nonzero(win)[0]
        wi = np.concatenate([np.arange(k * SIDES, (k + 1) * SIDES) for k in ks])

        shape = rs.RedlineShape(bind)

        for ang in (140.0, 147.0):
            mc.setAttr(CHILD + ".rotateZ", ang)
            mc.refresh(force=True)
            mc.setAttr(SKIN + ".algorithmType", 5)
            mc.refresh(force=True)
            p_alg5 = read(src)
            p0, _ = inject(np.zeros((n, 3)))
            star = shape(p_alg5, p0, ang)

            cols = []
            for axis in range(3):
                off = np.zeros((n, 3))
                off[:, axis] = 1.0
                p_ax, _ = inject(off)
                cols.append(p_ax - p0)
            A_maya = np.stack(cols, axis=2)

            dc_raw = pinv_apply(A_maya, star - p0)
            p_inj, dc_sent = inject(dc_raw)

            print("\n" + "=" * 74)
            print("angle = %.0f" % ang)
            print("=" * 74)
            k = TARGET_ID
            print("  vertex %d  station %+.3f" % (k, bind[k, 0]))
            print("  1) |dc_raw|  = %.6f" % np.linalg.norm(dc_raw[k]))
            print("     |dc_sent| = %.6f   （写入数组后读回）"
                  % np.linalg.norm(dc_sent[k]))
            print("     两者差   = %.3e"
                  % np.linalg.norm(dc_raw[k] - dc_sent[k]))
            print("  2) |p* - p_alg5| = %.6f （该点目标是否继承 alg5 位置）"
                  % np.linalg.norm(star[k] - p_alg5[k]))
            print("     |p* - p0|     = %.6f" % np.linalg.norm(star[k] - p0[k]))
            pred = p0 + np.einsum("nij,nj->ni", A_maya, dc_sent)
            print("  3) |p_inj - (p0 + A dc_sent)| = %.3e"
                  % np.linalg.norm(p_inj[k] - pred[k]))

            # 全网格 dc 分布
            mag = np.linalg.norm(dc_raw, axis=1)
            print("\n  dc 全网格：max %.4f  p99 %.4f  >16 的顶点 %d"
                  % (mag.max(), np.percentile(mag, 99),
                     int((mag > BUDGET + 1e-9).sum())))
            print("  窗口 dc：max %.4f  （顶点 %d）"
                  % (mag[wi].max(), int(wi[np.argmax(mag[wi])])))
            print("  恰好等于 16 的顶点数（|dc-16|<1e-4）：%d"
                  % int((np.abs(mag - BUDGET) < 1e-4).sum()))

            # 显式压到预算
            capped = dc_raw.copy()
            m = np.linalg.norm(capped, axis=1)
            over = m > BUDGET
            capped[over] *= (BUDGET / m[over])[:, None]
            p_cap, _ = inject(capped)
            d_cap = np.linalg.norm(p_cap - star, axis=1)
            d_raw = np.linalg.norm(p_inj - star, axis=1)
            print("\n  显式压到 %.0f 后：" % BUDGET)
            print("    窗口误差 max  %.6f （未压 %.6f）"
                  % (d_cap[wi].max(), d_raw[wi].max()))
            print("    顶点 %d 误差 %.6f （未压 %.6f）"
                  % (k, d_cap[k], d_raw[k]))
            print("    顶点 %d 位移变化 %.6f"
                  % (k, np.linalg.norm(p_cap[k] - p_inj[k])))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

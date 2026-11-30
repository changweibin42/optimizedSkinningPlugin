# -*- coding: utf-8 -*-
r"""实测 Maya 实际使用的中心响应 A_Maya。

算法 8 的 FixedFit 路径：center = center + corFitOffsets[vertex]，
然后 vertexTransform 求值。中心偏移对最终位置严格仿射，
精确位移 = (Σ w_j R_j − R_blend)·Δc（再按对象空间与 envelope 换算）。

用四次求值测出来：
  零偏移            -> p_zero
  +X / +Y / +Z 单位偏移 -> 各取一次，减 p_zero 得 A_Maya 的三列

    mayapy tests/measure_amaya.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ocd_elbow_reference_latest as ref  # noqa: E402

SCENE = r"D:\maya2024\scenes\ndj\test09.ma"
CASE = Path(r"D:\tmp\ocd_case3.json")
SKIN = "optimizedSkinCluster1"
CHILD = "L_Ankle_jnt"
PREVIEW = "case3LiveOutlinePreview1"
SIDES, RINGS = 80, 201
BUDGET = 16.0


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
        nb = len(case["bones"])

        W = np.zeros((n, nb))
        for i, entry in enumerate(case["weightsSparse"]):
            for bidx, w in entry.items():
                k = int(bidx)
                if 0 <= k < nb:
                    W[i, k] = float(w)
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)

        quats = []
        for k in range(nb):
            pre = np.asarray(case["bones"][k]["bindPreMatrix"], float).reshape(4, 4)
            wor = np.asarray(case["bones"][k]["worldMatrix"], float).reshape(4, 4)
            rel = pre @ wor
            mmat = om.MMatrix(rel.flatten().tolist())
            eu = om.MTransformationMatrix(mmat).rotation()
            q = eu.asQuaternion()
            quats.append((q.x, q.y, q.z, q.w))
        A_py = ref.center_response(W, quats)

        def shape_of(name):
            if mc.nodeType(name) == "mesh":
                return name
            sh = mc.listRelatives(name, shapes=True, noIntermediate=True,
                                  fullPath=True, type="mesh") or []
            return sh[0] if sh else None

        src = shape_of("pCylinderTarget")
        prev = shape_of(PREVIEW)

        def read(shape):
            for _ in range(2):
                mc.dgeval(shape)
                mc.refresh(force=True)
            s = om.MSelectionList()
            s.add(shape)
            return np.asarray([[p.x, p.y, p.z] for p in om.MFnMesh(
                s.getDagPath(0)).getPoints(om.MSpace.kObject)])

        def inject(offsets):
            mc.setAttr(SKIN + ".algorithmType", 8)
            mc.setAttr(SKIN + ".corFitOffsets",
                       [float(v) for v in offsets.reshape(-1)],
                       type="doubleArray")
            mc.refresh(force=True)
            return read(src)

        p_star = read(prev)
        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)
        p_ocd = read(src)

        print("姿态 rotateZ = %.3f°" % abs(mc.getAttr(CHILD + ".rotateZ")))

        # ---- 四次求值测 A_Maya ----
        p_zero = inject(np.zeros((n, 3)))
        cols = []
        for axis in range(3):
            off = np.zeros((n, 3))
            off[:, axis] = 1.0
            p_axis = inject(off)
            cols.append(p_axis - p_zero)
        A_maya = np.stack(cols, axis=2)      # (n,3,3)：A_maya[i][:,k] = 第 k 列
        print("\nA_Maya 实测完成")

        # 自检：偏移减半，位移应减半
        off = np.zeros((n, 3))
        off[:, 0] = 0.5
        p_half = inject(off)
        half_err = np.abs((p_half - p_zero) - 0.5 * cols[0]).max()
        print("  线性自检（0.5X 应得到一半位移）：max 差 %.3e  %s"
              % (half_err, "通过" if half_err < 1e-6 else "**不通过**"))

        # ---- 对比 A_py 与 A_maya ----
        print("\n" + "=" * 76)
        print("Python A 与 Maya A 的对比")
        print("=" * 76)
        dA = np.abs(A_maya - A_py)
        print("  全网格逐元素最大差 %.4e" % dA.max())
        # 逐列范数对比
        for k in range(3):
            np_py = np.linalg.norm(A_py[:, :, k], axis=1)
            np_my = np.linalg.norm(A_maya[:, :, k], axis=1)
            print("  第 %d 列范数：py mean %.5f  maya mean %.5f  最大相对差 %.3e"
                  % (k, np_py.mean(), np_my.mean(),
                     np.abs(np_py - np_my).max() / max(np_py.mean(), 1e-12)))

        # ---- 重点顶点 ----
        st = bind[:, 0]
        for tag, idx in (("14395", 14395),):
            print("\n  顶点 %s（红线段最大行程点）：" % tag)
            print("    A_py   =\n%s" % np.array2string(A_py[idx], precision=6))
            print("    A_maya =\n%s" % np.array2string(A_maya[idx], precision=6))
            print("    差 =\n%s" % np.array2string(A_maya[idx] - A_py[idx],
                                                 precision=6))

        # ---- 预测 vs 实测注入 ----
        print("\n" + "=" * 76)
        print("交叉检查：p_pred = p0 + A·dc*")
        print("=" * 76)

        def pinv_apply(A, vec):
            dc = np.zeros((len(vec), 3))
            res = np.zeros(len(vec))
            for i in range(len(vec)):
                Ai = np.asarray(A[i], float)
                U, S, Vt = np.linalg.svd(Ai)
                Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
                dc[i] = (Vt.T @ np.diag(Sinv) @ U.T) @ vec[i]
                res[i] = np.linalg.norm(vec[i] - Ai @ dc[i])
            return dc, res

        dc_py, res_py = pinv_apply(A_py, p_star - p_zero)
        p_inj_py = inject(dc_py)
        pred_by_py = p_zero + np.einsum("nij,nj->ni", A_py, dc_py)
        print("  用 A_py 求 dc 并注入：")
        print("    Maya 注入输出 vs p*：max %.6f"
              % np.linalg.norm(p_inj_py - p_star, axis=1).max())
        print("    p0+A_py·dc vs Maya 注入输出：max %.6f"
              % np.linalg.norm(pred_by_py - p_inj_py, axis=1).max())

        dc_my, res_my = pinv_apply(A_maya, p_star - p_zero)
        p_inj_my = inject(dc_my)
        pred_by_my = p_zero + np.einsum("nij,nj->ni", A_maya, dc_my)
        err_my = np.linalg.norm(p_inj_my - p_star, axis=1)
        print("\n  用 A_maya 求 dc 并注入：")
        print("    残差 |e|：mean %.4e  max %.4e" % (res_my.mean(), res_my.max()))
        print("    Maya 注入输出 vs p*：mean %.6f  max %.6f"
              % (err_my.mean(), err_my.max()))
        print("    p0+A_maya·dc vs Maya 注入输出：max %.6f"
              % np.linalg.norm(pred_by_my - p_inj_my, axis=1).max())

        mag_my = np.linalg.norm(dc_my, axis=1)
        print("\n  |dc| 用 A_maya：mean %.4f  max %.4f  p99 %.4f"
              % (mag_my.mean(), mag_my.max(), np.percentile(mag_my, 99)))

        # ---- 红线窗口 ----
        ring_ids = np.array([
            (lambda seg: seg[int(np.argmax(bind[seg, 1]))])(
                np.arange(r * SIDES, (r + 1) * SIDES))
            for r in range(RINGS)])
        ring_st = st[ring_ids]
        mid_k = int(np.argmin(np.abs(ring_st)))
        mask = (ring_st >= -1.92) & (ring_st <= -0.24)
        sel = ring_ids[mask]

        print("\n" + "=" * 76)
        print("红线窗口（station -1.92 .. -0.24）")
        print("=" * 76)
        print("%10s %12s %12s %12s" % ("station", "A_py 注入", "A_maya 注入", "|dc_maya|"))
        for k in range(RINGS):
            if not mask[k]:
                continue
            i = ring_ids[k]
            print("%10.3f %12.6f %12.6f %12.4f"
                  % (ring_st[k], np.linalg.norm(p_inj_py[i] - p_star[i]),
                     np.linalg.norm(p_inj_my[i] - p_star[i]), mag_my[i]))

        print("\n  汇总：")
        print("    红线窗口 A_py   注入 max 误差 %.6f" % np.linalg.norm(
            p_inj_py[sel] - p_star[sel], axis=1).max())
        print("    红线窗口 A_maya 注入 max 误差 %.6f, 对应顶点 %d"
              % (err_my[sel].max(), int(sel[np.argmax(err_my[sel])])))
        print("    全网格 A_maya 注入 max 误差 %.6f, 对应顶点 %d"
              % (err_my.max(), int(np.argmax(err_my))))
        print("    红线窗口 |dc_maya| max %.4f（预算 %.0f 的 %.1f%%）"
              % (mag_my[sel].max(), BUDGET,
                 100.0 * mag_my[sel].max() / BUDGET))
        worst = int(sel[np.argmax(mag_my[sel])])
        print("      最大行程顶点 %d  station %.3f  |dc| %.4f  权重 %s"
              % (worst, st[worst], mag_my[worst],
                 np.array2string(W[worst], precision=4)))
        sv = np.linalg.svd(np.asarray(A_maya[worst], float), compute_uv=False)
        print("      该点 A_maya 奇异值 %s" % np.array2string(sv, precision=6))

        print("\n" + "=" * 76)
        print("判定")
        print("=" * 76)
        if np.linalg.norm(pred_by_my - p_inj_my, axis=1).max() < 1e-4:
            print("  A_maya 的线性预测与 Maya 实际输出一致 -> 响应确实是仿射的。")
        else:
            print("  A_maya 预测与实际输出仍有差 -> 查写入数组/展平顺序/顶点 ID。")
        if err_my.max() < 0.01:
            print("  红线轮廓可由中心精确复现（max %.6f）。" % err_my.max())
        else:
            print("  仍有残差 max %.6f，残差来自 A 的零空间（不可实现分量）。"
                  % err_my.max())
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

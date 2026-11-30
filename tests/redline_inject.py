# -*- coding: utf-8 -*-
r"""单帧注入对照：把「满意形状 − 当前 alg5」的差量转成中心偏移，用 alg8 正常求值。

用户方案：
  Δc_extra = A_i^+ (p* − p_alg5)
  Δc_total = Δc_alg5 + Δc_extra

注入后让插件用新中心求值（alg8 + corFitOffsets），
检查最终网格是否与 p* 重合，以及 ‖Δc_total‖ 是否在预算内。

验收三件事：
  1. 红线处的二次凹陷是否消失（对比 p* 与注入结果）
  2. 首尾是否顺接（相邻环的位移差）
  3. 内侧环距是否和认可版一致

    mayapy tests/redline_inject.py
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

        # ---- 权重与 A ----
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
        A = ref.center_response(W, quats)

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

        bend = abs(mc.getAttr(CHILD + ".rotateZ"))
        print("姿态 rotateZ = %.3f°" % bend)

        p_star = read(prev)

        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)
        p_ocd = read(src)

        mc.setAttr(SKIN + ".algorithmType", 0)
        mc.refresh(force=True)
        p0 = read(src)
        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)

        # ---- 现有 alg5 的中心偏移 ----
        dc_alg5 = np.asarray(case["diagnostics"]["ocdDeltaDump"], float).reshape(-1, 3)
        print("JSON 里 ocdDeltaDump: %s  |dc|max %.3f"
              % (dc_alg5.shape, np.linalg.norm(dc_alg5, axis=1).max()))

        # 核对：用 dc_alg5 可以复现 p_ocd 吗？
        pred_ocd = p0 + np.einsum("nij,nj->ni", A, dc_alg5)
        err_ocd = np.linalg.norm(pred_ocd - p_ocd, axis=1)
        print("  用 dc_alg5 复现 p_ocd：mean %.4e  max %.4e  %s"
              % (err_ocd.mean(), err_ocd.max(),
                 "一致" if err_ocd.max() < 1e-3 else "**不一致**"))

        # ---- 差量注入 ----
        target_delta = p_star - p_ocd
        dc_extra = np.zeros((n, 3))
        resid = np.zeros(n)
        for i in range(n):
            Ai = np.asarray(A[i], float)
            U, S, Vt = np.linalg.svd(Ai)
            Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
            Apinv = Vt.T @ np.diag(Sinv) @ U.T
            dc_extra[i] = Apinv @ target_delta[i]
            resid[i] = np.linalg.norm(target_delta[i] - Ai @ dc_extra[i])

        dc_total = dc_alg5 + dc_extra
        mag_total = np.linalg.norm(dc_total, axis=1)
        mag_extra = np.linalg.norm(dc_extra, axis=1)

        print("\n" + "=" * 76)
        print("差量注入的中心偏移")
        print("=" * 76)
        print("  |dc_extra|：mean %.4f  max %.4f" % (mag_extra.mean(), mag_extra.max()))
        print("  |dc_total|：mean %.4f  max %.4f  p99 %.4f"
              % (mag_total.mean(), mag_total.max(), np.percentile(mag_total, 99)))
        print("  残差 |e|：mean %.4e  max %.4e" % (resid.mean(), resid.max()))
        print("  |dc_total| 超预算 %d 个顶点（>%.0f）"
              % (int((mag_total > BUDGET).sum()), BUDGET))

        # ---- 注入并用 alg8 求值 ----
        flat = [float(v) for v in dc_total.reshape(-1)]
        mc.setAttr(SKIN + ".algorithmType", 8)
        mc.setAttr(SKIN + ".corFitOffsets", flat, type="doubleArray")
        mc.refresh(force=True)
        p_inj = read(src)

        d_vs_star = np.linalg.norm(p_inj - p_star, axis=1)
        print("\n" + "=" * 76)
        print("注入后与满意形状 p* 的偏差")
        print("=" * 76)
        print("  mean %.6f  max %.6f" % (d_vs_star.mean(), d_vs_star.max()))

        # ---- 红线区域详细 ----
        # 顶点顺序是 station-major 且 station 递减：每 80 点一个环，
        # 第 0 环 station=+12，第 200 环 station=-12。中线在 k=100。
        st = bind[:, 0]
        ring_ids = np.array([
            (lambda seg: seg[int(np.argmax(bind[seg, 1]))])(
                np.arange(r * SIDES, (r + 1) * SIDES))
            for r in range(RINGS)])
        ring_st = st[ring_ids]
        # 中线环索引 = station 最接近 0 的那一环
        mid_k = int(np.argmin(np.abs(ring_st)))
        print("\n中线环 k=%d  station=%.4f" % (mid_k, ring_st[mid_k]))
        mask = (ring_st >= -1.92) & (ring_st <= -0.24)
        sel = ring_ids[mask]

        print("\n" + "=" * 76)
        print("红线段（station -0.24 .. -1.92，%d 环）" % len(sel))
        print("=" * 76)
        print("%10s %12s %12s %12s" % ("station", "alg5 偏差", "注入后偏差", "|dc_total|"))
        for k in range(RINGS):
            if not mask[k]:
                continue
            i = ring_ids[k]
            print("%10.3f %12.6f %12.6f %12.4f"
                  % (ring_st[k],
                     np.linalg.norm(p_ocd[i] - p_star[i]),
                     np.linalg.norm(p_inj[i] - p_star[i]),
                     mag_total[i]))

        # ---- 首尾顺接：相邻环位移差 ----
        print("\n" + "=" * 76)
        print("首尾顺接（内侧逐环位移的二阶差分，越小越顺）")
        print("=" * 76)
        seg_lo, seg_hi = 12, 40    # 与预览脚本的窗口一致
        # 从 mid_k 往 station 负方向展开（与预览的 lower_rings 一致）
        lo_rings = ring_ids[mid_k::-1]
        d_star = p_star[lo_rings, :2] - p_ocd[lo_rings, :2]
        d_inj = p_inj[lo_rings, :2] - p_ocd[lo_rings, :2]
        for tag, d in (("满意 p*", d_star), ("注入结果", d_inj)):
            if len(d) > seg_hi + 2:
                win = d[max(0, seg_lo - 1):seg_hi + 2]
                d2 = np.diff(win, n=2, axis=0)
                print("  %-8s 窗口内二阶差分 max %.5f" % (tag, np.abs(d2).max()))

        # ---- 内侧环距 ----
        print("\n" + "=" * 76)
        print("内侧环距（相邻环在内轨上的距离，绕中线前后各 10 环）")
        print("=" * 76)
        print("%10s %12s %12s %12s" % ("station", "alg5", "满意 p*", "注入"))
        for k in range(max(0, mid_k - 10), min(RINGS - 1, mid_k + 10)):
            i0, i1 = ring_ids[k], ring_ids[k + 1]
            print("%10.3f %12.5f %12.5f %12.5f"
                  % (ring_st[k],
                     np.linalg.norm(p_ocd[i1, :2] - p_ocd[i0, :2]),
                     np.linalg.norm(p_star[i1, :2] - p_star[i0, :2]),
                     np.linalg.norm(p_inj[i1, :2] - p_inj[i0, :2])))

        print("\n" + "=" * 76)
        print("判定")
        print("=" * 76)
        if d_vs_star.max() < 0.01:
            print("  注入结果与 p* 重合（max %.6f）-> 红线形状能由 CoR 自己画出来。"
                  % d_vs_star.max())
        elif d_vs_star.max() < 0.05:
            print("  接近（max %.6f），残余可能来自残差或求解细节。" % d_vs_star.max())
        else:
            print("  偏差明显（max %.6f），需要查。" % d_vs_star.max())

        over = mag_total > BUDGET
        if over.any():
            print("  注意：%d 个顶点 |dc_total| 超预算，最大 %.1f（预算 %.0f）。"
                  % (int(over.sum()), mag_total.max(), BUDGET))
            print("  这些点若在真实求解中被截断，会重现折角。")
        else:
            print("  所有顶点 |dc_total| 都在预算内。")
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
r"""单帧注入：直接反解总偏移 dc_star = pinv(A)*(p_star - p0)，用 alg8 注入。

按用户方案做两个对照：

  对照 1  基线自检
    p0     = 同一帧、同一网格的零偏移 alg8 输出（等同于基础 CoR）
    dc_base = pinv(A)*(p_ocd - p0)
    先验数学重建 p0 + A·dc_base 的逐顶点误差，
    再把 dc_base 注入 Maya，比较实际输出。
    数学通过、注入失败 -> 查 A、空间换算、零偏移基线。

  对照 2  总偏移注入
    dc_star = pinv(A)*(p_star - p0)
    完整数组注入，记录红线段几何误差、最大行程及其顶点 ID。

验收：Maya 中的红线轮廓、首尾过渡、环距与满意版重合。

    mayapy tests/redline_inject2.py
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


def pinv_apply(A, vec):
    """逐顶点的 A^+ v，返回 (dc, 残差)。"""
    n = len(vec)
    dc = np.zeros((n, 3))
    res = np.zeros(n)
    for i in range(n):
        Ai = np.asarray(A[i], float)
        U, S, Vt = np.linalg.svd(Ai)
        Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
        dc[i] = (Vt.T @ np.diag(Sinv) @ U.T) @ vec[i]
        res[i] = np.linalg.norm(vec[i] - Ai @ dc[i])
    return dc, res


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

        def inject(offsets):
            """用 alg8 + corFitOffsets 注入，返回输出。"""
            mc.setAttr(SKIN + ".algorithmType", 8)
            mc.setAttr(SKIN + ".corFitOffsets",
                       [float(v) for v in offsets.reshape(-1)],
                       type="doubleArray")
            mc.refresh(force=True)
            return read(src)

        print("姿态 rotateZ = %.3f°" % abs(mc.getAttr(CHILD + ".rotateZ")))

        p_star = read(prev)

        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)
        p_ocd = read(src)

        # ---- 零偏移基线 ----
        mc.setAttr(SKIN + ".corFitOffsets", [], type="doubleArray")
        p_zero = inject(np.zeros((n, 3)))

        mc.setAttr(SKIN + ".algorithmType", 0)
        mc.refresh(force=True)
        p_alg0 = read(src)

        d0 = np.linalg.norm(p_zero - p_alg0, axis=1)
        print("\n零偏移 alg8 vs alg0：mean %.4e  max %.4e  %s"
              % (d0.mean(), d0.max(),
                 "一致（p0 可用零偏移得到）" if d0.max() < 1e-3 else "**不一致**"))

        # ================= 对照 1：基线自检 =================
        print("\n" + "=" * 76)
        print("对照 1  基线自检：dc_base = pinv(A)*(p_ocd - p0)")
        print("=" * 76)
        dc_base, res_base = pinv_apply(A, p_ocd - p_zero)
        recon = p_zero + np.einsum("nij,nj->ni", A, dc_base)
        err_math = np.linalg.norm(recon - p_ocd, axis=1)
        print("  数学重建误差：mean %.4e  max %.4e" % (err_math.mean(), err_math.max()))
        print("  残差 |e|：mean %.4e  max %.4e" % (res_base.mean(), res_base.max()))
        print("  |dc_base|：mean %.4f  max %.4f"
              % (np.linalg.norm(dc_base, axis=1).mean(),
                 np.linalg.norm(dc_base, axis=1).max()))

        p_inj_base = inject(dc_base)
        err_inj = np.linalg.norm(p_inj_base - p_ocd, axis=1)
        print("  Maya 注入后 vs p_ocd：mean %.4e  max %.4e  %s"
              % (err_inj.mean(), err_inj.max(),
                 "一致" if err_inj.max() < 1e-3 else "**不一致**"))

        # ================= 对照 2：总偏移注入 =================
        print("\n" + "=" * 76)
        print("对照 2  总偏移：dc_star = pinv(A)*(p_star - p0)")
        print("=" * 76)
        dc_star, res_star = pinv_apply(A, p_star - p_zero)
        mag = np.linalg.norm(dc_star, axis=1)
        recon2 = p_zero + np.einsum("nij,nj->ni", A, dc_star)
        err_math2 = np.linalg.norm(recon2 - p_star, axis=1)
        print("  数学重建误差：mean %.4e  max %.4e" % (err_math2.mean(), err_math2.max()))
        print("  残差 |e|：mean %.4e  max %.4e" % (res_star.mean(), res_star.max()))
        print("  |dc*|：mean %.4f  max %.4f  p99 %.4f"
              % (mag.mean(), mag.max(), np.percentile(mag, 99)))

        p_inj = inject(dc_star)
        d_star = np.linalg.norm(p_inj - p_star, axis=1)
        print("  Maya 注入后 vs p*：mean %.6f  max %.6f" % (d_star.mean(), d_star.max()))

        # ---- 环索引 ----
        st = bind[:, 0]
        ring_ids = np.array([
            (lambda seg: seg[int(np.argmax(bind[seg, 1]))])(
                np.arange(r * SIDES, (r + 1) * SIDES))
            for r in range(RINGS)])
        ring_st = st[ring_ids]
        mid_k = int(np.argmin(np.abs(ring_st)))
        mask = (ring_st >= -1.92) & (ring_st <= -0.24)
        sel = ring_ids[mask]

        print("\n" + "=" * 76)
        print("红线段（station -1.92 .. -0.24，%d 环）" % len(sel))
        print("=" * 76)
        print("%10s %12s %12s %12s" % ("station", "注入vs p*", "|dc*|", "残差"))
        order = [k for k in range(RINGS) if mask[k]]
        for k in order:
            i = ring_ids[k]
            print("%10.3f %12.6f %12.4f %12.6f"
                  % (ring_st[k], np.linalg.norm(p_inj[i] - p_star[i]),
                     mag[i], res_star[i]))

        print("\n  红线段汇总：")
        print("    注入 vs p* 最大 %.6f" % d_star[sel].max())
        print("    |dc*| max %.4f（预算 %.0f 的 %.1f%%）"
              % (mag[sel].max(), BUDGET, 100.0 * mag[sel].max() / BUDGET))
        worst = int(sel[np.argmax(mag[sel])])
        print("    最大行程顶点 %d  station %.3f  |dc*| %.4f"
              % (worst, st[worst], mag[worst]))
        sv = np.linalg.svd(np.asarray(A[worst], float), compute_uv=False)
        print("      该点权重 %s" % np.array2string(W[worst], precision=4))
        print("      该点 A 奇异值 %s" % np.array2string(sv, precision=6))

        # ---- 首尾顺接 ----
        print("\n" + "=" * 76)
        print("首尾顺接（内侧位移二阶差分，窗口 12..40）")
        print("=" * 76)
        lo = ring_ids[mid_k::-1]
        for tag, P in (("满意 p*", p_star), ("注入", p_inj)):
            d = P[lo, :2] - p_ocd[lo, :2]
            if len(d) > 42:
                win = d[11:42]
                print("  %-8s 二阶差分 max %.5f" % (tag, np.abs(np.diff(win, n=2, axis=0)).max()))

        # ---- 环距 ----
        print("\n" + "=" * 76)
        print("内侧环距（中线前后各 8 环）")
        print("=" * 76)
        print("%10s %12s %12s %12s" % ("station", "alg5", "满意 p*", "注入"))
        for k in range(max(0, mid_k - 8), min(RINGS - 1, mid_k + 8)):
            i0, i1 = ring_ids[k], ring_ids[k + 1]
            print("%10.3f %12.5f %12.5f %12.5f"
                  % (ring_st[k],
                     np.linalg.norm(p_ocd[i1, :2] - p_ocd[i0, :2]),
                     np.linalg.norm(p_star[i1, :2] - p_star[i0, :2]),
                     np.linalg.norm(p_inj[i1, :2] - p_inj[i0, :2])))

        print("\n" + "=" * 76)
        print("判定")
        print("=" * 76)
        print("  基线：数学 %.2e / 注入 %.2e   -> %s"
              % (err_math.max(), err_inj.max(),
                 "注入路径正常" if err_inj.max() < 1e-3 else "注入路径有问题"))
        print("  总偏移：Maya 输出 vs p*  max %.6f  -> %s"
              % (d_star.max(),
                 "重合" if d_star.max() < 0.01 else
                 ("接近" if d_star.max() < 0.05 else "偏差明显")))
        print("  红线段总行程 max %.4f（预算 %.0f）" % (mag[sel].max(), BUDGET))
        over = mag > BUDGET
        print("  全网格超预算顶点 %d 个，最大 %.1f"
              % (int(over.sum()), mag.max()))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

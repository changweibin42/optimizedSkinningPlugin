# -*- coding: utf-8 -*-
r"""诊断：满意的红线造型能否由 CoR 中心实现？

按用户方案，在同一姿态取三份顶点：
  p0 = 基础 CoR（alg0）
  p_ocd = 当前 alg5 输出（未修正）
  p* = 满意形状（test09.ma 里的 case3LiveOutlinePreview1）

计算：
  u_i* = p_i* - p_i^0
  dc_i* = A_i^+ u_i*          （最短候选中心偏移）
  e_i = u_i* - A_i dc_i*

判读两个量：
  ||e_i||       不可实现的位移。红线附近接近零 => CoR 能驱动所需方向
  ||dc_i*||     所需中心行程。换回世界单位，与预算 16 比较

    mayapy tests/redline_feasibility.py
"""
import json
import math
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
HALF = 6.0


def smoothstep(v):
    t = np.clip(v, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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
        print("case3 JSON：bind %s" % (bind.shape,))

        # ---- 形状名 ----
        def shape_of(name):
            if mc.nodeType(name) == "mesh":
                return name
            sh = mc.listRelatives(name, shapes=True, noIntermediate=True,
                                  fullPath=True, type="mesh") or []
            return sh[0] if sh else None

        src_shape = shape_of("pCylinderTarget")
        prev_shape = shape_of(PREVIEW)
        print("源形状 %s   预览形状 %s" % (src_shape, prev_shape))
        assert src_shape and prev_shape

        sl = om.MSelectionList()

        def read(shape):
            for _ in range(2):
                mc.dgeval(shape)
                mc.refresh(force=True)
            s = om.MSelectionList()
            s.add(shape)
            return np.asarray([[p.x, p.y, p.z] for p in om.MFnMesh(
                s.getDagPath(0)).getPoints(om.MSpace.kObject)])

        # ---- 姿态 ----
        bend = abs(mc.getAttr(CHILD + ".rotateZ"))
        print("当前姿态：%s.rotateZ = %.4f°" % (CHILD, bend))

        # p* 直接从预览网格取
        p_star = read(prev_shape)
        print("p*  (满意形状) %s" % (p_star.shape,))

        # p_ocd = alg5 输出（pCylinderTarget 上）
        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)
        p_ocd = read(src_shape)

        # p0 = 基础 CoR（alg0），读完立刻恢复 5
        mc.setAttr(SKIN + ".algorithmType", 0)
        mc.refresh(force=True)
        p0 = read(src_shape)
        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)

        d_od = np.linalg.norm(p_ocd - p0, axis=1)
        d_st = np.linalg.norm(p_star - p0, axis=1)
        print("\n位移量级（相对基础 CoR p0）：")
        print("  当前 alg5  : mean %.5f  max %.5f" % (d_od.mean(), d_od.max()))
        print("  满意形状 p*: mean %.5f  max %.5f" % (d_st.mean(), d_st.max()))
        print("  p* 与 alg5 的差：mean %.5f  max %.5f"
              % (np.linalg.norm(p_star - p_ocd, axis=1).mean(),
                 np.linalg.norm(p_star - p_ocd, axis=1).max()))

        # ---- A_i ----
        # weightsSparse 是 [{bone_idx_str: weight}, ...]
        nb = len(case["bones"])
        W = np.zeros((len(bind), nb))
        for i, entry in enumerate(case["weightsSparse"]):
            for bidx, w in entry.items():
                k = int(bidx)
                if 0 <= k < nb:
                    W[i, k] = float(w)
        sums = W.sum(axis=1, keepdims=True)
        W = W / np.maximum(sums, 1e-12)

        # 骨骼相对变换：bindPreMatrix * worldMatrix（JSON 里都是行主序 16 数）
        quats, trans = [], []
        for k in range(nb):
            pre = np.asarray(case["bones"][k]["bindPreMatrix"], float).reshape(4, 4)
            wor = np.asarray(case["bones"][k]["worldMatrix"], float).reshape(4, 4)
            rel = pre @ wor
            mmat = om.MMatrix(rel.flatten().tolist())
            eu = om.MTransformationMatrix(mmat).rotation()
            q = eu.asQuaternion()
            quats.append((q.x, q.y, q.z, q.w))
            trans.append((rel[3, 0], rel[3, 1], rel[3, 2]))

        A = ref.center_response(W, quats)
        print("\nA_i 构造完成：%s  骨骼数 %d" % (A.shape, nb))
        print("  权重非零顶点 %d / %d" % (int((sums[:, 0] > 1e-12).sum()),
                                          len(bind)))

        # ---- 诊断 ----
        u_star = p_star - p0
        # 伪逆：A_i 秩 2，用 SVD
        dc = np.zeros((len(bind), 3))
        e = np.zeros((len(bind), 3))
        for i in range(len(bind)):
            Ai = np.asarray(A[i], float)
            U, S, Vt = np.linalg.svd(Ai)
            Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
            Apinv = Vt.T @ np.diag(Sinv) @ U.T
            dc[i] = Apinv @ u_star[i]
            e[i] = u_star[i] - Ai @ dc[i]

        ne = np.linalg.norm(e, axis=1)
        dc_norm = np.linalg.norm(dc, axis=1)

        print("\n" + "=" * 78)
        print("全网格诊断")
        print("=" * 78)
        print("  ||e|| 不可实现位移：mean %.5f  max %.5f  p99 %.5f"
              % (ne.mean(), ne.max(), np.percentile(ne, 99)))
        print("  ||dc|| 中心行程  ：mean %.4f  max %.4f  p99 %.4f"
              % (dc_norm.mean(), dc_norm.max(), np.percentile(dc_norm, 99)))

        # ---- 红线区域：内轨附近（y 最大那侧），|station| 小 ----
        st = bind[:, 0]
        # 内轨 = 每环 y 最大
        ring_ids = []
        for r in range(RINGS):
            seg = np.arange(r * SIDES, (r + 1) * SIDES)
            ring_ids.append(seg[int(np.argmax(bind[seg, 1]))])
        ring_ids = np.array(ring_ids)
        ring_st = st[ring_ids]

        print("\n" + "=" * 78)
        print("内轨逐环（红线段所在）")
        print("=" * 78)
        print("%10s %12s %12s %12s %12s"
              % ("station", "|u*|", "|dc*|", "|e|", "dc 方向"))
        for k in range(0, RINGS, 4):
            if abs(ring_st[k]) > 3.0:
                continue
            i = ring_ids[k]
            d = dc[i]
            mag = np.linalg.norm(d)
            dirn = d / mag if mag > 1e-12 else np.zeros(3)
            print("%10.3f %12.5f %12.5f %12.5f   (%+.3f,%+.3f,%+.3f)"
                  % (ring_st[k], np.linalg.norm(u_star[i]), mag, ne[i],
                     dirn[0], dirn[1], dirn[2]))

        # ---- 关键区段（用户红线：s 约 -0.24 到 -1.92）----
        print("\n" + "=" * 78)
        print("红线段（station 约 -0.24 .. -1.92）")
        print("=" * 78)
        mask = (ring_st >= -1.92) & (ring_st <= -0.24)
        sel = ring_ids[mask]
        print("  段内环数 %d" % len(sel))
        print("  ||e||   ：mean %.5f  max %.5f"
              % (ne[sel].mean(), ne[sel].max()))
        print("  ||dc||  ：mean %.4f  max %.4f" % (dc_norm[sel].mean(),
                                                   dc_norm[sel].max()))
        worst = sel[np.argmax(dc_norm[sel])]
        print("  最大行程所在：顶点 %d  station %.3f  ||dc|| %.4f"
              % (worst, st[worst], dc_norm[worst]))
        print("  预算 16 的 %.1f%%" % (100.0 * dc_norm[sel].max() / 16.0))

        print("\n" + "=" * 78)
        print("判定")
        print("=" * 78)
        if ne[sel].max() < 0.05:
            print("  ||e|| 很小 -> 红线形状在 CoR 中心的可驱动范围内。")
        else:
            print("  ||e|| 偏大（max %.4f）-> 有位移中心驱动不出来。" % ne[sel].max())
        if dc_norm[sel].max() < 16.0:
            print("  ||dc|| 在预算内 -> 单帧可实现。")
        else:
            print("  ||dc|| 超预算（%.1f 倍）-> 需限制或改目标。"
                  % (dc_norm[sel].max() / 16.0))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

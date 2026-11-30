# -*- coding: utf-8 -*-
r"""140° 对拍：共享造型逻辑 vs UI 保存的满意版 p*。

通过标准：逐顶点最大差接近零（浮点容差内）。

    mayapy tests/redline_shape_check.py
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
BEND = 140.0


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

        def shape_of(name):
            if mc.nodeType(name) == "mesh":
                return name
            sh = mc.listRelatives(name, shapes=True, noIntermediate=True,
                                  fullPath=True, type="mesh") or []
            return sh[0] if sh else None

        src = shape_of("pCylinderTarget")
        prev = shape_of(PREVIEW)

        def read(shape):
            for _ in range(3):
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

        bend = abs(mc.getAttr(CHILD + ".rotateZ"))
        print("场景姿态 rotateZ = %.3f°" % bend)
        if abs(bend - BEND) > 1e-6:
            print("提示：场景不是 %.0f°，仍按场景姿态对拍" % BEND)

        p_star_ui = read(prev)

        # original = 自动算法 5 输出
        mc.setAttr(SKIN + ".algorithmType", 5)
        mc.refresh(force=True)
        original = read(src)

        # cor = 零偏移算法 8 输出（= 基础 CoR）
        cor = inject(np.zeros((len(bind), 3)))

        # 共享逻辑生成 p_star
        shape = rs.RedlineShape(bind)
        p_star_py = shape(original, cor, bend)

        d = np.linalg.norm(p_star_py - p_star_ui, axis=1)
        print("\n共享逻辑 vs UI 满意版：")
        print("  mean %.4e  max %.4e  p99 %.4e"
              % (d.mean(), d.max(), np.percentile(d, 99)))
        worst = int(np.argmax(d))
        print("  最大差顶点 %d  station %+.4f  d=%.6f"
              % (worst, bind[worst, 0], d[worst]))
        print("    UI    (%+.6f, %+.6f, %+.6f)" % tuple(p_star_ui[worst]))
        print("    shared(%+.6f, %+.6f, %+.6f)" % tuple(p_star_py[worst]))

        ok = d.max() < 1e-6
        print("\n判定：%s" % ("通过（逐顶点一致）" if ok else "**未通过**"))

        if not ok:
            # 分层定位：先看 correct() 前的 original / cor 是否一致
            print("\n分层核对：")
            mc.setAttr(SKIN + ".algorithmType", 0)
            mc.refresh(force=True)
            alg0 = read(src)
            print("  零偏移 alg8 vs alg0：max %.3e"
                  % np.abs(cor - alg0).max())
            # 关掉内层 115–140 再比
            saved = shape.close_crease_gap
            shape.close_crease_gap = lambda pts, b: None
            p_no_gap = shape(original, cor, bend)
            shape.close_crease_gap = saved
            d2 = np.linalg.norm(p_no_gap - p_star_ui, axis=1)
            print("  关掉 close_crease_gap 后与 UI 的差：max %.4e" % d2.max())
            means = "关闭内层更接近" if d2.max() < d.max() else "关闭内层更远"
            print("  -> %s" % means)
        return 0 if ok else 1
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())

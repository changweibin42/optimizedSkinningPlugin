# -*- coding: utf-8 -*-
r"""在 140° 让用户在 Maya 里跑脚本时导出 points，与共享逻辑逐个中间量对比。

用法（在 Maya 的脚本编辑器里，脚本跑完后执行）：
    exec(open(r"...\tests\redline_export_ui.py").read())
    export_ui_points()

导出到 D:\tmp\ui_points.npy。
"""
import numpy as np

OUT = r"D:\tmp\ui_points.npy"


def export_ui_points():
    import maya.cmds as cmds
    import maya.api.OpenMaya as om

    shape = cmds.listRelatives("case3LiveOutlinePreview1", shapes=True,
                               noIntermediate=True, fullPath=True)[0]
    sel = om.MSelectionList()
    sel.add(shape)
    pts = np.array([(p.x, p.y, p.z)
                    for p in om.MFnMesh(sel.getDagPath(0)).getPoints(om.MSpace.kObject)])
    np.save(OUT, pts)
    print("saved", pts.shape, "->", OUT)
    return pts


if __name__ == "__main__":
    export_ui_points()

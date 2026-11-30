# -*- coding: utf-8 -*-
r"""Maya 内验证：局部中心求解 vs 满意版红线造型。

用法（在 Maya 的脚本编辑器里）：

    exec(open(r"D:\optimizedSkinningPlugin\tests\verify_local_in_maya.py").read())
    verify_local()

或先打开 test09.ma，再把路径改成你本地的仓库位置。

它会：
  1. 在场景里创建左侧（原 alg5）和右侧（局部中心求解）两个对照网格
  2. 拖 L_Ankle_jnt.rotateZ，两个网格自动更新
  3. 打印每一帧的误差统计

停止：  verify_local_stop()
"""
import numpy as np

# ---- 配置 ----
CASE = r"D:\tmp\ocd_case3.json"
SKIN = "optimizedSkinCluster1"
SOURCE = "pCylinderTarget"
CHILD = "L_Ankle_jnt"
SIDES, RINGS = 80, 201
BUDGET = 16.0
OFFSET_X = 30.0          # 右侧预览的横向偏移，避免重叠

_STATE = {}


def _read_shape(shape, cmds, om):
    for _ in range(2):
        cmds.dgeval(shape)
        cmds.refresh(force=True)
    sel = om.MSelectionList()
    sel.add(shape)
    return np.asarray([[p.x, p.y, p.z] for p in om.MFnMesh(
        sel.getDagPath(0)).getPoints(om.MSpace.kObject)])


def _pinv_apply(A, vec, idx=None):
    n = len(vec)
    dc = np.zeros((n, 3))
    sel = np.arange(n) if idx is None else idx
    for i in sel:
        Ai = np.asarray(A[i], float)
        U, S, Vt = np.linalg.svd(Ai)
        Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
        dc[i] = (Vt.T @ np.diag(Sinv) @ U.T) @ vec[i]
    return dc


def verify_local():
    import json
    import maya.cmds as cmds
    import maya.api.OpenMaya as om
    import sys

    verify_local_stop()

    # 造型逻辑。用 exec(open(...)) 方式运行时 __file__ 不存在，
    # 所以允许通过环境变量或已配置的 sys.path 找到 redline_shape。
    import os
    try:
        from redline_shape import RedlineShape
    except ImportError:
        candidates = []
        env_dir = os.environ.get("REDLINE_TESTS_DIR", "")
        if env_dir:
            candidates.append(env_dir)
        here = os.path.dirname(os.path.abspath(globals().get("__file__", ""))) \
            if globals().get("__file__") else ""
        if here:
            candidates.append(here)
        candidates.append(r"D:\optimizedSkinningPlugin\ocd-hinge-core-5179456\tests")
        for cand in candidates:
            if cand and os.path.isfile(os.path.join(cand, "redline_shape.py")):
                sys.path.insert(0, cand)
                break
        from redline_shape import RedlineShape

    with open(CASE, encoding="utf-8") as fh:
        case = json.load(fh)
    bind = np.asarray(case["mesh"]["bindPoints"], float)
    n = len(bind)
    faces = case["mesh"]["faces"]

    src = cmds.listRelatives(SOURCE, shapes=True, noIntermediate=True,
                             fullPath=True)[0]

    shape = RedlineShape(bind)
    aligned = shape.aligned
    ring_st = bind[aligned, 0].mean(axis=1)
    core_rings = np.nonzero((ring_st >= -1.92) & (ring_st <= -0.24))[0]
    core = aligned[core_rings].ravel()
    lo, hi = int(core_rings.min()), int(core_rings.max())
    joint_rings = np.r_[np.arange(max(0, lo - 2), lo),
                        np.arange(hi + 1, min(RINGS, hi + 3))]
    joint = aligned[joint_rings].ravel()
    inside = np.unique(np.r_[core, joint])
    outside = np.setdiff1d(np.arange(n), inside)

    def read(shape_name):
        return _read_shape(shape_name, cmds, om)

    def inject(offsets):
        cmds.setAttr(SKIN + ".algorithmType", 8)
        cmds.setAttr(SKIN + ".corFitOffsets",
                     [float(v) for v in offsets.reshape(-1)],
                     type="doubleArray")
        cmds.refresh(force=True)
        return read(src)

    # 建两个对照网格：左=alg5 原版，右=局部求解
    left = cmds.createNode("transform", name="verify_left#")
    right = cmds.createNode("transform", name="verify_right#")
    cmds.setAttr(right + ".translateX", OFFSET_X)
    for node in (left, right):
        sel = om.MSelectionList()
        sel.add(node)
        om.MFnMesh().create(
            [om.MPoint(*map(float, p)) for p in bind],
            [len(f) for f in faces],
            [int(i) for f in faces for i in f],
            parent=sel.getDependNode(0))
        cmds.sets(node, edit=True, forceElement="initialShadingGroup")

    left_shape = cmds.listRelatives(left, shapes=True, fullPath=True)[0]
    right_shape = cmds.listRelatives(right, shapes=True, fullPath=True)[0]

    def set_points(shape_name, pts):
        sel = om.MSelectionList()
        sel.add(shape_name)
        om.MFnMesh(sel.getDagPath(0)).setPoints(
            [om.MPoint(*map(float, p)) for p in pts], om.MSpace.kObject)

    print("=" * 62)
    print("verify_local: 左=alg5 原版  右=局部中心求解")
    print("拖 %s.rotateZ 观察，数据每帧打印一次" % CHILD)
    print("=" * 62)

    state = {"busy": False, "prev_bend": None, "job": -1,
             "left": left, "right": right}

    def update():
        if state["busy"] or not cmds.objExists(right):
            return
        if cmds.getAttr(SKIN + ".algorithmType") != 5:
            return
        bend = abs(cmds.getAttr(CHILD + ".rotateZ"))
        if state["prev_bend"] is not None and abs(bend - state["prev_bend"]) < 1e-9:
            return
        state["busy"] = True
        try:
            # p0 = 基础 CoR
            cmds.setAttr(SKIN + ".algorithmType", 0)
            cmds.refresh(force=True)
            p0 = read(src)
            # p_alg5
            cmds.setAttr(SKIN + ".algorithmType", 5)
            cmds.refresh(force=True)
            p_alg5 = read(src)
            # p*
            star = shape(p_alg5, p0, bend)
            # A 实测
            cols = []
            for a in range(3):
                off = np.zeros((n, 3))
                off[:, a] = 1.0
                cols.append(inject(off) - p0)
            A = np.stack(cols, axis=2)
            # 求解
            dc_alg5 = _pinv_apply(A, p_alg5 - p0)
            delta = np.zeros((n, 3))
            delta[inside] = (star - p_alg5)[inside]
            dc_local = _pinv_apply(A, delta, idx=inside)
            dc = dc_alg5 + dc_local
            mag = np.linalg.norm(dc, axis=1)
            over = mag > BUDGET
            if over.any():
                dc[over] *= (BUDGET / mag[over])[:, None]
            p_out = inject(dc)

            set_points(left_shape, p_alg5)
            set_points(right_shape, p_out)
            state["prev_bend"] = bend

            e_core = np.linalg.norm(p_out[core] - star[core], axis=1).max()
            e_joint = np.linalg.norm(p_out[joint] - star[joint], axis=1).max()
            e_out = np.linalg.norm(p_out[outside] - p_alg5[outside], axis=1).max()
            mag2 = np.linalg.norm(dc, axis=1)
            print("bend %6.1f | core %.2e  joint %.2e  outside %.2e | "
                  "dc core %.2f joint %.2f | capped %d (inside %d)"
                  % (bend, e_core, e_joint, e_out,
                     mag2[core].max(), mag2[joint].max(),
                     int(over.sum()), int(over[inside].sum())))
        finally:
            state["busy"] = False

    update()
    state["job"] = cmds.scriptJob(idleEvent=update, killWithScene=True)
    _STATE.clear()
    _STATE.update(state)
    print("已创建：%s (左)  %s (右)" % (left, right))


def verify_local_stop():
    import maya.cmds as cmds
    state = _STATE
    if state.get("job", -1) > 0 and cmds.scriptJob(exists=state["job"]):
        cmds.scriptJob(kill=state["job"], force=True)
    _STATE.clear()
    print("已停止更新")

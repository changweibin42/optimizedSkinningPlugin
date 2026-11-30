# -*- coding: utf-8 -*-
r"""Maya 内验证：局部中心求解（核心区 + 两圈接头 + 窗外 alg5）。

用法（Maya 脚本编辑器）：

    TESTS = r"D:\optimizedSkinningPlugin\ocd-hinge-core-5179456\tests"
    import sys, os
    sys.path.insert(0, TESTS)
    os.environ["REDLINE_TESTS_DIR"] = TESTS
    exec(open(TESTS + r"\run_verify.py", encoding="utf-8").read())
    run_verify()

拖 L_Ankle_jnt.rotateZ，两个对照网格同步更新。
停止：  stop_verify()
"""
import numpy as np

CASE = r"D:\tmp\ocd_case3.json"
SKIN = "optimizedSkinCluster1"
SOURCE = "pCylinderTarget"
CHILD = "L_Ankle_jnt"
SIDES, RINGS = 80, 201
BUDGET = 16.0
CORE_LO, CORE_HI = -1.92, -0.36
JOINT_RINGS = 2
TOL = 1e-6
OFFSET_X = 30.0

_STATE = {}


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _pinv_apply(A, vec, idx=None):
    n = len(vec)
    dc = np.zeros((n, 3))
    sel = np.arange(n) if idx is None else np.asarray(idx)
    for i in sel:
        Ai = np.asarray(A[i], float)
        U, S, Vt = np.linalg.svd(Ai)
        Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
        dc[i] = (Vt.T @ np.diag(Sinv) @ U.T) @ vec[i]
    return dc


def _build_regions(shape):
    aligned = shape.aligned
    ring_st = shape.bind[aligned, 0].mean(axis=1)
    core_rings = np.nonzero((ring_st >= CORE_LO - TOL) &
                            (ring_st <= CORE_HI + TOL))[0]
    lo, hi = int(core_rings.min()), int(core_rings.max())
    core = aligned[core_rings].ravel()

    head = np.arange(max(0, lo - JOINT_RINGS), lo)
    tail = np.arange(hi + 1, min(RINGS, hi + 1 + JOINT_RINGS))

    alpha = np.zeros(shape.bind.shape[0])
    alpha[core] = 1.0
    for d, r in enumerate(reversed(head), start=1):
        alpha[aligned[r]] = _smoothstep(1.0 - d / (JOINT_RINGS + 1.0))
    for d, r in enumerate(tail, start=1):
        alpha[aligned[r]] = _smoothstep(1.0 - d / (JOINT_RINGS + 1.0))

    joint = np.r_[aligned[head].ravel(), aligned[tail].ravel()]
    inside = np.unique(np.r_[core, joint])
    rest = np.setdiff1d(np.arange(shape.bind.shape[0]), inside)
    return dict(core=core, joint=joint, rest=rest, inside=inside,
                alpha=alpha, core_rings=core_rings, head=head, tail=tail,
                ring_st=ring_st)


def verify_local_stop():
    """Stop the idle update and leave the created meshes in place."""
    import maya.cmds as cmds
    state = _STATE
    job = state.get("job", -1)
    if job is not None and job > 0:
        try:
            if cmds.scriptJob(exists=job):
                cmds.scriptJob(kill=job, force=True)
        except Exception:
            pass
    _STATE.clear()
    print("stopped")


def verify_local():
    import json
    import os
    import sys
    import maya.cmds as cmds
    import maya.api.OpenMaya as om

    verify_local_stop()

    try:
        from redline_shape import RedlineShape
    except ImportError:
        cand = os.environ.get("REDLINE_TESTS_DIR", "")
        if cand and os.path.isfile(os.path.join(cand, "redline_shape.py")):
            sys.path.insert(0, cand)
        from redline_shape import RedlineShape

    with open(CASE, encoding="utf-8") as fh:
        case = json.load(fh)
    bind = np.asarray(case["mesh"]["bindPoints"], float)
    n = len(bind)
    faces = case["mesh"]["faces"]
    src = cmds.listRelatives(SOURCE, shapes=True, noIntermediate=True,
                             fullPath=True)[0]

    shape = RedlineShape(bind)
    reg = _build_regions(shape)
    core, joint, rest = reg["core"], reg["joint"], reg["rest"]
    alpha = reg["alpha"]

    def read(name):
        for _ in range(2):
            cmds.dgeval(name)
            cmds.refresh(force=True)
        sel = om.MSelectionList()
        sel.add(name)
        return np.asarray([[p.x, p.y, p.z] for p in om.MFnMesh(
            sel.getDagPath(0)).getPoints(om.MSpace.kObject)])

    def inject(offsets):
        cmds.setAttr(SKIN + ".algorithmType", 8)
        cmds.setAttr(SKIN + ".corFitOffsets",
                     [float(v) for v in offsets.reshape(-1)],
                     type="doubleArray")
        cmds.refresh(force=True)
        return read(src)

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

    def set_points(name, pts):
        sel = om.MSelectionList()
        sel.add(name)
        om.MFnMesh(sel.getDagPath(0)).setPoints(
            [om.MPoint(*map(float, p)) for p in pts], om.MSpace.kObject)

    print("=" * 70)
    print("verify_local: left = alg5, right = layered local solve")
    print("core %d  joint %d  rest %d" % (len(core), len(joint), len(rest)))
    print("=" * 70)

    state = {"busy": False, "prev": None, "job": -1,
             "left": left, "right": right}

    def update():
        if state["busy"] or not cmds.objExists(right):
            return
        if cmds.getAttr(SKIN + ".algorithmType") != 5:
            return
        bend = abs(cmds.getAttr(CHILD + ".rotateZ"))
        if state["prev"] is not None and abs(bend - state["prev"]) < 1e-9:
            return
        state["busy"] = True
        try:
            cmds.setAttr(SKIN + ".algorithmType", 0)
            cmds.refresh(force=True)
            p0 = read(src)
            cmds.setAttr(SKIN + ".algorithmType", 5)
            cmds.refresh(force=True)
            p_alg5 = read(src)
            star = shape(p_alg5, p0, bend)

            cols = []
            for a in range(3):
                off = np.zeros((n, 3))
                off[:, a] = 1.0
                cols.append(inject(off) - p0)
            A = np.stack(cols, axis=2)

            dc_alg5 = _pinv_apply(A, p_alg5 - p0)
            dc_star = _pinv_apply(A, star - p0, idx=reg["inside"])
            dc = dc_alg5.copy()
            a_ = alpha[:, None]
            dc[reg["inside"]] = (1.0 - a_[reg["inside"]]) * dc_alg5[reg["inside"]] \
                + a_[reg["inside"]] * dc_star[reg["inside"]]
            mag = np.linalg.norm(dc, axis=1)
            over = mag > BUDGET
            if over.any():
                dc[over] *= (BUDGET / mag[over])[:, None]

            p_out = inject(dc)
            set_points(left_shape, p_alg5)
            set_points(right_shape, p_out)
            state["prev"] = bend

            p_mix = (1.0 - a_) * p_alg5 + a_ * (p0 + np.einsum(
                "nij,nj->ni", A, dc_star))
            e_core = np.linalg.norm(p_out[core] - star[core], axis=1).max()
            e_joint = np.linalg.norm(p_out[joint] - star[joint], axis=1).max()
            e_rest = np.linalg.norm(p_out[rest] - p_alg5[rest], axis=1).max()
            e_mix = np.linalg.norm(p_out - p_mix, axis=1).max()
            mag2 = np.linalg.norm(dc, axis=1)
            print("bend %6.1f | core %.2e joint %.2e rest %.2e mix %.2e | "
                  "dc core %.2f joint %.2f | capped %d (inside %d)"
                  % (bend, e_core, e_joint, e_rest, e_mix,
                     mag2[core].max(), mag2[joint].max(),
                     int(over.sum()), int(over[reg["inside"]].sum())))
        finally:
            state["busy"] = False

    update()
    state["job"] = cmds.scriptJob(idleEvent=update, killWithScene=True)
    _STATE.clear()
    _STATE.update(state)
    print("created: %s (left)  %s (right)" % (left, right))

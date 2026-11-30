# -*- coding: utf-8 -*-
r"""Viewport check: the crease fix solved purely from bind geometry.

No preview target is used at run time. Rings 97 and 103 stay anchored where
algorithm 5 puts them; rings 98 to 102 are solved so that each longitudinal edge
gets

    length = bind_length * ratio(theta, depth)
    direction = the shape target's direction

where depth is the bind midpoint's signed depth toward the pit, and the ratio
law is quadratic in depth with coefficients linear in the bend angle.

Two meshes are created so the comparison is direct:
  left   algorithm 5, the current automatic path
  right  the pure-centre solve

Drag L_Ankle_jnt.rotateZ and both update. Statistics print once per pose change.

    TESTS = r"D:\optimizedSkinningPlugin\ocd-hinge-core-5179456\tests"
    import sys, os
    sys.path.insert(0, TESTS)
    os.environ["REDLINE_TESTS_DIR"] = TESTS
    exec(open(TESTS + r"\run_verify.py", encoding="utf-8").read())
    run_band()

    stop_verify()
"""
import numpy as np

CASE = r"D:\tmp\ocd_case3.json"
SKIN = "optimizedSkinCluster1"
SOURCE = "pCylinderTarget"
CHILD = "L_Ankle_jnt"
SIDES, RINGS = 80, 201
BUDGET = 16.0
LO_RING, HI_RING = 97, 103
FREE = np.arange(98, 103)
OFFSET_X = 30.0

# ratio = a + b*d + c*d^2 ; coef_i(deg) = m_i * deg + k_i
COEF = ((-0.005357, 1.0780),
        (-0.001263, 0.0836),
        (0.000715, -0.0696))

_STATE = {}


def _ratio_law(deg, depth):
    a = COEF[0][0] * deg + COEF[0][1]
    b = COEF[1][0] * deg + COEF[1][1]
    c = COEF[2][0] * deg + COEF[2][1]
    return a + b * depth + c * depth * depth


def _pinv_batch(A):
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    Sinv = np.where(S > 1e-8, 1.0 / np.maximum(S, 1e-30), 0.0)
    return np.einsum("nji,nj,nkj->nik", Vt, Sinv, U)


def _signed_turn(a, b, c):
    u = b - a
    v = c - b
    return np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0],
                                 u[0] * v[0] + u[1] * v[1]))


def band_verify():
    import json
    import os
    import sys
    import maya.cmds as cmds
    import maya.api.OpenMaya as om

    band_stop()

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
    faces = case["mesh"]["faces"]
    n = len(bind)
    src = cmds.listRelatives(SOURCE, shapes=True, noIntermediate=True,
                             fullPath=True)[0]

    shape = RedlineShape(bind)
    aligned = shape.aligned

    def ring_frame(k):
        ids = aligned[k]
        pts = bind[ids, :2]
        center = pts.mean(axis=0)
        rad = np.linalg.norm(pts - center, axis=1)
        pit_id = ids[int(np.argmax(bind[ids, 1]))]
        nrm = bind[pit_id, :2] - center
        nn = np.linalg.norm(nrm)
        return ids, center, float(rad.mean()), (nrm / nn if nn > 1e-9
                                                else np.array([0.0, 1.0]))

    frames = {k: ring_frame(k) for k in range(LO_RING, HI_RING + 1)}
    pre = {}
    for k in range(LO_RING, HI_RING):
        ids0, c0, r0, nrm = frames[k]
        ids1, c1, r1, _ = frames[k + 1]
        ctr = 0.5 * (c0 + c1)
        rad = 0.5 * (r0 + r1)
        for c in range(SIDES):
            a = int(aligned[k, c])
            b = int(aligned[k + 1, c])
            lb = float(np.linalg.norm(bind[b, :2] - bind[a, :2]))
            mid = 0.5 * (bind[a, :2] + bind[b, :2])
            depth = float((mid - ctr) @ nrm) / max(rad, 1e-9)
            pre[(k, c)] = (lb, depth)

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

    left = cmds.createNode("transform", name="band_left#")
    right = cmds.createNode("transform", name="band_right#")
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

    print("=" * 74)
    print("band_verify: left = alg5, right = pure-centre solve")
    print("rings %d..%d anchored, %d..%d free"
          % (LO_RING, LO_RING, FREE.min(), FREE.max()))
    print("=" * 74)

    state = {"busy": False, "prev": None, "job": -1}
    free_v = aligned[FREE].ravel()

    def update():
        if state["busy"] or not cmds.objExists(right):
            return
        # do not require a particular algorithmType: a previous run may have
        # left it on another value, and the solve sets what it needs itself
        bend = abs(cmds.getAttr(CHILD + ".rotateZ"))
        if state["prev"] is not None and abs(bend - state["prev"]) < 1e-9:
            return
        state["busy"] = True
        try:
            try:
                cmds.setAttr(SKIN + ".algorithmType", 0)
            except Exception:
                pass
            cmds.refresh(force=True)
            p0 = read(src)
            cmds.setAttr(SKIN + ".algorithmType", 5)
            cmds.refresh(force=True)
            p5 = read(src)
            star = shape(p5, p0, bend)

            cols = []
            for a in range(3):
                off = np.zeros((n, 3))
                off[:, a] = 1.0
                cols.append(inject(off) - p0)
            A = np.stack(cols, axis=2)
            Apinv = _pinv_batch(A)
            dc_alg5 = np.einsum("nij,nj->ni", Apinv, p5 - p0)

            tgt = {}
            for k in range(LO_RING, HI_RING):
                for c in range(SIDES):
                    a = int(aligned[k, c])
                    b = int(aligned[k + 1, c])
                    want = star[b, :2] - star[a, :2]
                    lw = np.linalg.norm(want)
                    if lw < 1e-12:
                        tgt[(k, c)] = np.zeros(2)
                        continue
                    lb, depth = pre[(k, c)]
                    tgt[(k, c)] = want / lw * (lb * _ratio_law(bend, depth))

            nf = len(free_v)
            idx_of = {int(v): i for i, v in enumerate(free_v)}
            rows, rhs = [], []
            for k in range(LO_RING, HI_RING):
                for c in range(SIDES):
                    vi = int(aligned[k, c])
                    vj = int(aligned[k + 1, c])
                    t = tgt[(k, c)]
                    base = (p0[vj, :2] - p0[vi, :2]).astype(float)
                    if vj not in idx_of:
                        base = base + A[vj, :2, :] @ dc_alg5[vj]
                    if vi not in idx_of:
                        base = base - A[vi, :2, :] @ dc_alg5[vi]
                    for dim in range(2):
                        row = np.zeros(3 * nf)
                        if vj in idx_of:
                            j = idx_of[vj]
                            row[3 * j:3 * j + 3] += A[vj, dim, :]
                        if vi in idx_of:
                            i2 = idx_of[vi]
                            row[3 * i2:3 * i2 + 3] -= A[vi, dim, :]
                        rows.append(row)
                        rhs.append(t[dim] - base[dim])
            M = np.array(rows)
            bv = np.array(rhs)
            sol = np.linalg.solve(M.T @ M + 1e-3 * np.eye(3 * nf), M.T @ bv)
            dc = dc_alg5.copy()
            for vid, i in idx_of.items():
                dc[vid] = sol[3 * i:3 * i + 3]
            mag = np.linalg.norm(dc, axis=1)
            over = mag > BUDGET
            if over.any():
                dc[over] *= (BUDGET / mag[over])[:, None]
                mag = np.linalg.norm(dc, axis=1)

            p_out = inject(dc)
            set_points(left_shape, p5)
            set_points(right_shape, p_out)
            state["prev"] = bend

            err_len, err_dir = [], []
            for k in range(LO_RING, HI_RING):
                for c in range(SIDES):
                    a = int(aligned[k, c])
                    b = int(aligned[k + 1, c])
                    got = p_out[b, :2] - p_out[a, :2]
                    want = star[b, :2] - star[a, :2]
                    err_len.append(abs(np.linalg.norm(got)
                                       - np.linalg.norm(want)))
                    if np.linalg.norm(got) > 1e-9 and np.linalg.norm(want) > 1e-9:
                        cs = (got @ want) / (np.linalg.norm(got)
                                             * np.linalg.norm(want))
                        err_dir.append(np.degrees(np.arccos(
                            np.clip(cs, -1.0, 1.0))))
            turn5 = np.array([_signed_turn(p5[aligned[99, c], :2],
                                           p5[aligned[100, c], :2],
                                           p5[aligned[101, c], :2])
                              for c in range(SIDES)])
            turno = np.array([_signed_turn(p_out[aligned[99, c], :2],
                                           p_out[aligned[100, c], :2],
                                           p_out[aligned[101, c], :2])
                              for c in range(SIDES)])
            lens = [np.linalg.norm(p_out[aligned[k + 1, c], :2]
                                   - p_out[aligned[k, c], :2])
                    for k in range(LO_RING, HI_RING) for c in range(SIDES)]
            print("bend %6.1f | len_err %.5f dir_err %.2f deg | "
                  "turn %6.2f -> %6.2f | min_len %.5f | "
                  "|dc|win %.3f capped %d (in %d)"
                  % (bend, float(np.mean(err_len)), float(np.mean(err_dir)),
                     float(np.median(turn5)), float(np.median(turno)),
                     float(min(lens)), mag[free_v].max(),
                     int(over.sum()), int(over[free_v].sum())))
        finally:
            # leave the node on the automatic path so the next read is normal
            try:
                cmds.setAttr(SKIN + ".algorithmType", 5)
                cmds.setAttr(SKIN + ".corFitOffsets", [], type="doubleArray")
            except Exception:
                pass
            state["busy"] = False

    update()
    state["job"] = cmds.scriptJob(idleEvent=update, killWithScene=True)
    state["update"] = update
    _STATE.clear()
    _STATE.update(state)
    print("created: %s (left)  %s (right)" % (left, right))


def band_refresh():
    """Run one update now. Useful where idle events do not fire."""
    upd = _STATE.get("update")
    if upd is None:
        print("band_verify() is not running")
        return
    _STATE["prev"] = None
    upd()


def band_stop():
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

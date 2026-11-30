# -*- coding: utf-8 -*-
r"""Does the compression ratio depend on the bend angle?

The preview mesh in the scene does not update headlessly, so the target for
other poses is generated with RedlineShape, which is what reproduces the saved
140 degree preview to 1.5e-06. Its inputs, the base CoR and algorithm 5 outputs,
do change with pose, so the ratios it produces can differ across angles.

For each angle: fit ratio against signed depth, and report the ratio at the pit,
the side and the far column for every edge group.

    mayapy tests/ratio_vs_angle.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import redline_shape as rs  # noqa: E402

SCENE = r"D:\maya2024\scenes\ndj\test09.ma"
CASE = r"D:\tmp\ocd_case3.json"
SKIN = "optimizedSkinCluster1"
CHILD = "L_Ankle_jnt"
SIDES, RINGS = 80, 201
LO_RING, HI_RING = 97, 103
ANGLES = (118.0, 125.0, 130.0, 135.0, 140.0, 147.0)


def main():
    import maya.standalone
    maya.standalone.initialize(name="python")
    try:
        import maya.cmds as mc
        import maya.api.OpenMaya as om

        mc.loadPlugin("optimizedSkinningPlugin.mll", quiet=True)
        mc.file(SCENE, open=True, force=True)

        with open(CASE, encoding="utf-8") as fh:
            case = json.load(fh)
        bind = np.asarray(case["mesh"]["bindPoints"], float)
        n = len(bind)
        src = mc.listRelatives("pCylinderTarget", shapes=True,
                               noIntermediate=True, fullPath=True)[0]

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
            return read(src)

        shape = rs.RedlineShape(bind)
        aligned = shape.aligned
        ring_st = bind[aligned, 0].mean(axis=1)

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

        print("%7s %10s %10s %10s %10s %10s"
              % ("angle", "corr", "resid_rms", "at_pit", "at_side", "at_far"))
        rows = []
        for ang in ANGLES:
            mc.setAttr(CHILD + ".rotateZ", ang)
            mc.refresh(force=True)
            mc.setAttr(SKIN + ".algorithmType", 0)
            mc.refresh(force=True)
            p0 = read(src)
            mc.setAttr(SKIN + ".algorithmType", 5)
            mc.refresh(force=True)
            p5 = read(src)
            star = shape(p5, p0, ang)

            depths, ratios, weights = [], [], []
            per_group = {}
            for g in range(HI_RING - LO_RING - 1):
                k = LO_RING + g
                ids0, c0, r0, nrm = frames[k]
                ids1, c1, r1, _ = frames[k + 1]
                ctr = 0.5 * (c0 + c1)
                rad = 0.5 * (r0 + r1)
                gp = []
                for c in range(SIDES):
                    a = int(aligned[k, c])
                    b = int(aligned[k + 1, c])
                    l_bind = np.linalg.norm(bind[b, :2] - bind[a, :2])
                    if l_bind < 1e-9:
                        continue
                    l_tgt = np.linalg.norm(star[b, :2] - star[a, :2])
                    mid = 0.5 * (bind[a, :2] + bind[b, :2])
                    depth = float((mid - ctr) @ nrm) / max(rad, 1e-9)
                    r = l_tgt / l_bind
                    depths.append(depth)
                    ratios.append(r)
                    weights.append(l_bind)
                    gp.append((c, depth, r))
                per_group[k] = gp

            d = np.array(depths)
            r = np.array(ratios)
            w = np.array(weights)
            A = np.column_stack([np.ones_like(d), d, d * d])
            coef, *_ = np.linalg.lstsq(A * w[:, None] ** 0.5, r * w ** 0.5,
                                       rcond=None)
            pred = A @ coef
            res = r - pred
            rms = float(np.sqrt(np.average(res ** 2, weights=w)))
            cc = np.corrcoef(d, r)[0, 1]

            # ratio at pit / side / far, averaged over groups
            def at(d0):
                sel = np.abs(d - d0) < 0.25
                return float(r[sel].mean()) if sel.any() else float("nan")
            print("%7.1f %10.4f %10.4f %10.4f %10.4f %10.4f"
                  % (ang, cc, rms, at(1.07), at(0.0), at(-1.07)))
            rows.append(dict(ang=ang, cc=cc, rms=rms, coef=coef,
                             pit=at(1.07), side=at(0.0), far=at(-1.07),
                             per_group=per_group, depths=d, ratios=r))

        # does the centre group ratio track the angle?
        print("\ncentre group 99->100 ratio at the pit column, per angle")
        for row in rows:
            gp = row["per_group"][99]
            sel = [x for x in gp if x[1] > 0.9]
            if sel:
                print("  %.0f deg  ratio %.4f  (n=%d)"
                      % (row["ang"], np.mean([x[2] for x in sel]), len(sel)))

        print("\ncoefficients per angle (ratio = a + b d + c d^2)")
        for row in rows:
            c0, c1, c2 = row["coef"]
            print("  %.0f deg  a %.4f  b %.4f  c %.4f" % (row["ang"], c0, c1, c2))

        # spread across angles at fixed depth
        print("\nratio spread across angles at three depths")
        print("%10s %10s %10s %10s" % ("depth", "mean", "min", "max"))
        for d0 in (1.07, 0.5, 0.0, -0.5, -1.07):
            vals = []
            for row in rows:
                sel = np.abs(row["depths"] - d0) < 0.25
                if sel.any():
                    vals.append(row["ratios"][sel].mean())
            if vals:
                print("%10.2f %10.4f %10.4f %10.4f"
                      % (d0, np.mean(vals), np.min(vals), np.max(vals)))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())
